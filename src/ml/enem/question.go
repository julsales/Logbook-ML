// Package enem imports ENEM exam questions (maritaca-ai/enem) and retrieves
// them by embedding similarity to the content a student is studying. These
// are the base questions of the ML track's Front A (specs/features/ml-track.md).
package enem

import (
	"fmt"
	"strings"
)

// Area is one of the four ENEM knowledge areas.
type Area string

const (
	AreaLinguagens Area = "linguagens"
	AreaHumanas    Area = "humanas"
	AreaNatureza   Area = "natureza"
	AreaMatematica Area = "matematica"
)

// Areas lists every ENEM area in exam order.
var Areas = []Area{AreaLinguagens, AreaHumanas, AreaNatureza, AreaMatematica}

// AlternativeLetters are the ENEM answer options in order.
var AlternativeLetters = []string{"A", "B", "C", "D", "E"}

// Question is one text-only ENEM question.
type Question struct {
	ID           string   `json:"id"`
	Year         int      `json:"year"`
	Number       int      `json:"number"`
	Area         Area     `json:"area"`
	Stem         string   `json:"stem"`
	Alternatives []string `json:"alternatives"`
	AnswerKey    string   `json:"answerKey"`
}

// AreaForNumber maps a question number to its area using the regular ENEM
// layout: day one is 1–45 Linguagens and 46–90 Humanas; day two is 91–135
// Natureza and 136–180 Matemática.
func AreaForNumber(number int) (Area, bool) {
	switch {
	case number >= 1 && number <= 45:
		return AreaLinguagens, true
	case number >= 46 && number <= 90:
		return AreaHumanas, true
	case number >= 91 && number <= 135:
		return AreaNatureza, true
	case number >= 136 && number <= 180:
		return AreaMatematica, true
	default:
		return "", false
	}
}

// ParseArea accepts canonical area names and the official Portuguese labels
// such as "Ciências Humanas e suas Tecnologias".
func ParseArea(raw string) (Area, bool) {
	normalized := strings.ToLower(strings.TrimSpace(raw))
	if normalized == "" {
		return "", false
	}
	for _, rule := range []struct {
		marker string
		area   Area
	}{
		{"human", AreaHumanas},
		{"natur", AreaNatureza},
		{"matem", AreaMatematica},
		{"lingu", AreaLinguagens},
	} {
		if strings.Contains(normalized, rule.marker) {
			return rule.area, true
		}
	}
	return "", false
}

// CorrectAlternative returns the text of the alternative named by AnswerKey.
func (q Question) CorrectAlternative() (string, error) {
	for i, letter := range AlternativeLetters {
		if letter == q.AnswerKey && i < len(q.Alternatives) {
			return q.Alternatives[i], nil
		}
	}
	return "", fmt.Errorf("question %s: answer key %q has no alternative", q.ID, q.AnswerKey)
}

// EmbeddingText is the text the retrieval submodel embeds for a question.
func (q Question) EmbeddingText() string {
	var b strings.Builder
	b.WriteString(strings.TrimSpace(q.Stem))
	for i, alternative := range q.Alternatives {
		if i >= len(AlternativeLetters) {
			break
		}
		b.WriteString("\n")
		b.WriteString(AlternativeLetters[i])
		b.WriteString(") ")
		b.WriteString(strings.TrimSpace(alternative))
	}
	return b.String()
}
