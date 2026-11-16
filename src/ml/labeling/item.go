// Package labeling turns derived questions into blind annotation sheets,
// reads the annotators' labels back, measures their agreement with Cohen's
// kappa, and produces the final questao_valida dataset (ML track RF03).
package labeling

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strconv"

	"github.com/Logbook-Team/Logbook-ML/src/ml/derived"
	"github.com/Logbook-Team/Logbook-ML/src/ml/enem"
)

// Criteria are the four closed questions behind questao_valida; a derived
// question is valid only when every criterion holds.
var Criteria = []string{
	"consistente_gabarito", // the answer does not contradict the base answer key
	"mesmo_conteudo",       // it covers the same content as the base question
	"independente",         // it is answerable without seeing the base question
	"resposta_unica",       // exactly one of its alternatives is correct, and it is the marked one
}

// Item is one derived question to label, with everything needed downstream.
type Item struct {
	ItemID   string `json:"itemId"`
	BaseID   string `json:"baseId"`
	Split    string `json:"split"`
	Area     string `json:"area"`
	Year     int    `json:"year"`
	Model    string `json:"model"`
	Index    int    `json:"index"`
	Base     string `json:"base"`
	Key      string `json:"key"`
	Question string `json:"question"`
	// Alternatives and DerivedKey are the derived multiple-choice options
	// (A–E) and the letter the model marked as correct; Answer is that
	// option's text.
	Alternatives []string `json:"alternatives,omitempty"`
	DerivedKey   string   `json:"derivedKey,omitempty"`
	Answer       string   `json:"answer"`
}

// BuildItems expands format-valid generations into labelable items. Item ids
// are opaque so annotation sheets do not reveal which model wrote a question.
func BuildItems(generations []derived.Generation, bases map[string]enem.Question) ([]Item, error) {
	var items []Item
	for _, g := range generations {
		if !g.FormatValid {
			continue
		}
		base, ok := bases[g.BaseID]
		if !ok {
			return nil, fmt.Errorf("generation references unknown base question %s", g.BaseID)
		}
		correct, err := base.CorrectAlternative()
		if err != nil {
			return nil, err
		}
		document, err := derived.Document(base)
		if err != nil {
			return nil, err
		}
		for i, pair := range g.Pairs {
			items = append(items, Item{
				ItemID:       opaqueID(g.Model, g.BaseID, i),
				BaseID:       g.BaseID,
				Split:        g.Split,
				Area:         string(base.Area),
				Year:         base.Year,
				Model:        g.Model,
				Index:        i,
				Base:         document,
				Key:          base.AnswerKey + ") " + correct,
				Question:     pair.Question,
				Alternatives: pair.Alternatives,
				DerivedKey:   pair.Key,
				Answer:       pair.Answer,
			})
		}
	}
	return items, nil
}

func opaqueID(model, baseID string, index int) string {
	sum := sha256.Sum256([]byte(model + "\x00" + baseID + "\x00" + strconv.Itoa(index)))
	return hex.EncodeToString(sum[:6])
}
