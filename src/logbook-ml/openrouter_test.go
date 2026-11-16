package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestOpenRouterSendsFixedArraysAsObjectsAndReturnsArrays(t *testing.T) {
	var sent map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer k" {
			t.Errorf("missing bearer key")
		}
		body, _ := io.ReadAll(r.Body)
		json.Unmarshal(body, &sent)
		content := "Aqui está:\n```json\n{\"item_1\":{\"x\":\"a\"},\"item_2\":{\"x\":\"b\"}}\n```"
		json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]any{"content": content}}}})
	}))
	defer server.Close()
	schema := map[string]any{"type": "array", "minItems": 2, "maxItems": 2, "items": map[string]any{"type": "object", "properties": map[string]any{"x": map[string]any{"type": "string"}}, "required": []string{"x"}}}
	got, err := openRouterJSON{Model: "qwen/qwen3-14b", Key: "k", URL: server.URL}.CompleteJSON(context.Background(), "qwen3:14b", "faça", "doc", schema, false)
	if err != nil {
		t.Fatal(err)
	}
	if got != `[{"x":"a"},{"x":"b"}]` {
		t.Fatalf("reply = %s", got)
	}
	wire := sent["response_format"].(map[string]any)["json_schema"].(map[string]any)["schema"].(map[string]any)
	if wire["type"] != "object" || wire["additionalProperties"] != false || sent["model"] != "qwen/qwen3-14b" {
		t.Fatalf("schema sent = %v, model = %v", wire, sent["model"])
	}
}

func TestOpenRouterKeyComesFromEnvFileWhenUnset(t *testing.T) {
	t.Setenv("OPENROUTER_API_KEY", "")
	path := filepath.Join(t.TempDir(), ".env")
	os.WriteFile(path, []byte("OUTRA=1\nOPENROUTER_API_KEY=\"segredo\"\n"), 0o600)
	key, err := openRouterKey(path)
	if err != nil || key != "segredo" {
		t.Fatalf("key = %q, %v", key, err)
	}
	if _, err := openRouterKey(filepath.Join(t.TempDir(), "nada")); err == nil || strings.Contains(err.Error(), "segredo") {
		t.Fatalf("missing file error = %v", err)
	}
}
