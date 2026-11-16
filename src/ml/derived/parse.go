package derived

import (
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
)

const (
	maxQuestionRunes    = 600
	maxAlternativeRunes = 400
)

var (
	errNoJSONArray = errors.New("no JSON array in reply")
	thinkBlock     = regexp.MustCompile(`(?s)<think>.*?</think>`)
	// keyLetter reads the correct letter from "B", "b", "B)" or "B) texto".
	keyLetter = regexp.MustCompile(`^\s*([A-Ea-e])\s*(?:$|[).:-])`)
)

type rawPair struct {
	Pergunta     string   `json:"pergunta"`
	Alternativas []string `json:"alternativas"`
	Correta      string   `json:"correta"`
	Question     string   `json:"question"`
	Alternatives []string `json:"alternatives"`
	Correct      string   `json:"correct"`
}

// ParseReply extracts exactly PerBase multiple-choice questions from a model
// reply. It tolerates reasoning blocks, code fences, prose around the JSON
// array, and letter labels on the alternatives, and rejects anything that is
// not three questions with five distinct alternatives and one correct letter.
func ParseReply(reply string) ([]Pair, error) {
	text := thinkBlock.ReplaceAllString(reply, "")
	start := strings.Index(text, "[")
	end := strings.LastIndex(text, "]")
	if start < 0 || end <= start {
		return nil, errNoJSONArray
	}
	var raw []rawPair
	if err := json.Unmarshal([]byte(text[start:end+1]), &raw); err != nil {
		return nil, fmt.Errorf("decode reply: %w", err)
	}
	if len(raw) != PerBase {
		return nil, fmt.Errorf("got %d questions, want %d", len(raw), PerBase)
	}
	pairs := make([]Pair, 0, PerBase)
	for i, item := range raw {
		pair, err := buildPair(item)
		if err != nil {
			return nil, fmt.Errorf("question %d: %w", i+1, err)
		}
		pairs = append(pairs, pair)
	}
	return pairs, nil
}

func buildPair(item rawPair) (Pair, error) {
	question := firstNonEmpty(item.Pergunta, item.Question)
	options := item.Alternativas
	if len(options) == 0 {
		options = item.Alternatives
	}
	switch {
	case question == "":
		return Pair{}, errors.New("empty question")
	case len([]rune(question)) > maxQuestionRunes:
		return Pair{}, errors.New("question too long")
	case len(options) != Alternatives:
		return Pair{}, fmt.Errorf("got %d alternatives, want %d", len(options), Alternatives)
	}
	alternatives := make([]string, len(options))
	seen := map[string]bool{}
	for i, option := range options {
		text := strings.TrimSpace(alternativeLetter.ReplaceAllString(option, ""))
		switch {
		case text == "":
			return Pair{}, fmt.Errorf("alternative %d is empty", i+1)
		case len([]rune(text)) > maxAlternativeRunes:
			return Pair{}, fmt.Errorf("alternative %d too long", i+1)
		}
		folded := strings.Join(sortedWords(text), " ")
		if seen[folded] {
			return Pair{}, fmt.Errorf("alternative %d repeats another", i+1)
		}
		seen[folded] = true
		alternatives[i] = text
	}
	match := keyLetter.FindStringSubmatch(firstNonEmpty(item.Correta, item.Correct))
	if match == nil {
		return Pair{}, errors.New("no correct letter A–E")
	}
	key := strings.ToUpper(match[1])
	return Pair{
		Question:     question,
		Alternatives: alternatives,
		Key:          key,
		Answer:       alternatives[strings.Index("ABCDE", key)],
	}, nil
}

func firstNonEmpty(values ...string) string {
	for _, value := range values {
		if trimmed := strings.TrimSpace(value); trimmed != "" {
			return trimmed
		}
	}
	return ""
}
