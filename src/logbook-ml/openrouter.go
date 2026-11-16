package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"logbook/internal/ai"
)

// openRouterJSON calls an OpenRouter model with a JSON schema, for offline
// dataset work only (derive-generate -api, derive-verify). The key comes from
// OPENROUTER_API_KEY in the environment or in an env file, and is never logged.
// Providers do not enforce minItems, so a fixed-length array schema is sent as
// an object with one property per element and turned back into an array.
type openRouterJSON struct {
	Model  string // OpenRouter id, e.g. qwen/qwen3-14b; the caller's model label is ignored
	Key    string
	URL    string
	Client *http.Client
}

func openRouterKey(envFile string) (string, error) {
	if key := strings.TrimSpace(os.Getenv("OPENROUTER_API_KEY")); key != "" {
		return key, nil
	}
	raw, err := os.ReadFile(envFile)
	if err != nil {
		return "", fmt.Errorf("OPENROUTER_API_KEY not set and %s unreadable", envFile)
	}
	for _, line := range strings.Split(string(raw), "\n") {
		if rest, ok := strings.CutPrefix(strings.TrimSpace(line), "OPENROUTER_API_KEY="); ok {
			if key := strings.Trim(strings.TrimSpace(rest), `"'`); key != "" {
				return key, nil
			}
		}
	}
	return "", fmt.Errorf("OPENROUTER_API_KEY missing from %s", envFile)
}

func (o openRouterJSON) CompleteJSON(ctx context.Context, _, instructions, document string, schema any, think bool) (string, error) {
	wire, fixed := objectForFixedArray(schema)
	unmark := strings.NewReplacer(ai.DocumentBegin, "", ai.DocumentEnd, "")
	user := unmark.Replace(instructions) + "\n\n" + ai.DocumentBegin + "\n" + unmark.Replace(document) + "\n" + ai.DocumentEnd
	body, err := json.Marshal(map[string]any{
		"model": o.Model, "temperature": 0.3, "max_tokens": 12000,
		"messages":        []map[string]string{{"role": "system", "content": ollamaSystemPrompt}, {"role": "user", "content": user}},
		"response_format": map[string]any{"type": "json_schema", "json_schema": map[string]any{"name": "saida", "strict": true, "schema": strictSchema(wire)}},
		"reasoning":       map[string]any{"enabled": think},
	})
	if err != nil {
		return "", err
	}
	content, err := o.post(ctx, body)
	if err != nil {
		return "", err
	}
	content = extractJSON(content)
	if !json.Valid([]byte(content)) {
		if think {
			// Some providers leak reasoning into the content; ask again without it.
			return o.CompleteJSON(ctx, "", instructions, document, schema, false)
		}
		return "", errors.New("reply is not JSON")
	}
	if fixed > 0 {
		return arrayFromObject(content, fixed)
	}
	return content, nil
}

func (o openRouterJSON) post(ctx context.Context, body []byte) (string, error) {
	url := o.URL
	if url == "" {
		url = "https://openrouter.ai/api/v1/chat/completions"
	}
	client := o.Client
	if client == nil {
		client = &http.Client{Timeout: 5 * time.Minute}
	}
	var lastErr error
	for attempt := range 4 {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			case <-time.After(time.Duration(2<<attempt) * time.Second):
			}
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
		if err != nil {
			return "", err
		}
		req.Header.Set("Authorization", "Bearer "+o.Key)
		req.Header.Set("Content-Type", "application/json")
		resp, err := client.Do(req)
		if err != nil {
			lastErr = err
			continue
		}
		var reply struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
			Error *struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		err = json.NewDecoder(io.LimitReader(resp.Body, 8<<20)).Decode(&reply)
		resp.Body.Close()
		switch {
		case err != nil:
			lastErr = fmt.Errorf("decode reply: %w", err)
		case reply.Error != nil:
			lastErr = fmt.Errorf("openrouter: %s", reply.Error.Message)
		case len(reply.Choices) == 0 || strings.TrimSpace(reply.Choices[0].Message.Content) == "":
			lastErr = errors.New("empty reply")
		default:
			return strings.TrimSpace(reply.Choices[0].Message.Content), nil
		}
	}
	return "", lastErr
}

// objectForFixedArray turns {"type":"array","maxItems":n,...} into an object
// with properties item_1..item_n, returning n (0 when schema is not one).
func objectForFixedArray(schema any) (any, int) {
	m, ok := schema.(map[string]any)
	if !ok || m["type"] != "array" {
		return schema, 0
	}
	n, ok := m["maxItems"].(int)
	if !ok || n <= 0 {
		return schema, 0
	}
	props, required := map[string]any{}, make([]string, 0, n)
	for i := 1; i <= n; i++ {
		key := fmt.Sprintf("item_%d", i)
		props[key] = m["items"]
		required = append(required, key)
	}
	return map[string]any{"type": "object", "properties": props, "required": required}, n
}

func arrayFromObject(content string, n int) (string, error) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal([]byte(content), &obj); err != nil {
		return "", err
	}
	parts := make([]string, 0, n)
	for i := 1; i <= n; i++ {
		if v, ok := obj[fmt.Sprintf("item_%d", i)]; ok {
			parts = append(parts, string(v))
		}
	}
	return "[" + strings.Join(parts, ",") + "]", nil
}

// strictSchema copies a schema adding additionalProperties:false to every
// object, as strict structured outputs require.
func strictSchema(v any) any {
	switch t := v.(type) {
	case map[string]any:
		out := make(map[string]any, len(t)+1)
		for k, x := range t {
			out[k] = strictSchema(x)
		}
		if out["type"] == "object" {
			out["additionalProperties"] = false
		}
		return out
	case []any:
		out := make([]any, len(t))
		for i, x := range t {
			out[i] = strictSchema(x)
		}
		return out
	default:
		return v
	}
}

// extractJSON keeps the outermost JSON object or array when a model writes
// prose or code fences around it.
func extractJSON(content string) string {
	content = strings.TrimSpace(content)
	if json.Valid([]byte(content)) {
		return content
	}
	for _, pair := range [][2]string{{"{", "}"}, {"[", "]"}} {
		start, end := strings.Index(content, pair[0]), strings.LastIndex(content, pair[1])
		if start >= 0 && end > start && json.Valid([]byte(content[start:end+1])) {
			return content[start : end+1]
		}
	}
	return content
}
