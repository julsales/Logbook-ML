package derived

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
)

// Verifier re-judges generated items with another, usually larger, model:
// for each item it sees the support text, the command and the five
// alternatives, and judges every alternative. An item passes when exactly one
// alternative is judged correct and it is the key. The generator's own blind
// self-check rejects many good items, so items it discarded are judged again;
// items discarded by structural checks stay discarded.
type Verifier struct {
	Completer StructuredCompleter
	Model     string
}

const verifyInstructions = `Você é um revisor de itens do ENEM. Leia o texto-base, o comando e as cinco alternativas.
Para CADA alternativa, decida se ela responde corretamente ao comando, considerando o texto-base e o conhecimento escolar. Seja rigoroso: uma alternativa defensável também conta como correta.
Responda só com o JSON pedido, com exatamente 5 julgamentos, na ordem A, B, C, D, E.`

var verifySchema = schemaObject(map[string]any{
	"julgamentos": schemaArray(schemaObject(map[string]any{
		"letra":   map[string]any{"type": "string", "enum": []string{"A", "B", "C", "D", "E"}},
		"correta": map[string]any{"type": "boolean"},
		"motivo":  schemaString,
	}, "letra", "correta", "motivo"), Alternatives),
}, "julgamentos")

// selfCheckReasons are the rejections the verifier may overturn.
var selfCheckReasons = []string{"self-check chose another letter", "self-check saw more than one correct alternative", errNoVerdict.Error()}

func overturnable(reason string) bool {
	for _, r := range selfCheckReasons {
		if reason == r {
			return true
		}
	}
	return false
}

// Verify returns g with Pairs replaced by the items the verifier passes and
// every other judged item moved to Rejected with the verifier's reason. Only
// cancelling ctx returns an error; a verifier failure rejects that item.
func (v Verifier) Verify(ctx context.Context, g Generation) (Generation, error) {
	if !g.FormatValid {
		return g, nil
	}
	candidates := append([]Pair(nil), g.Pairs...)
	var kept []Rejected
	for _, r := range g.Rejected {
		if overturnable(r.Reason) {
			candidates = append(candidates, r.Pair)
		} else {
			kept = append(kept, r)
		}
	}
	out := g
	out.Pairs, out.Rejected = nil, kept
	for _, item := range candidates {
		correct, err := v.judge(ctx, item)
		if ctx.Err() != nil {
			return Generation{}, ctx.Err()
		}
		if item.Signals == nil {
			item.Signals = &Signals{}
		}
		item.Signals.Verifier, item.Signals.VerifierCorrect = v.Model, correct
		switch {
		case err != nil:
			out.Rejected = append(out.Rejected, Rejected{Pair: item, Reason: "verifier failed"})
		case len(correct) == 1 && correct[0] == item.Key:
			out.Pairs = append(out.Pairs, item)
		case len(correct) == 0:
			out.Rejected = append(out.Rejected, Rejected{Pair: item, Reason: "verifier found no correct alternative"})
		case len(correct) > 1:
			out.Rejected = append(out.Rejected, Rejected{Pair: item, Reason: fmt.Sprintf("verifier found %d correct alternatives", len(correct))})
		default:
			out.Rejected = append(out.Rejected, Rejected{Pair: item, Reason: "verifier disagrees with the key"})
		}
	}
	return out, nil
}

func (v Verifier) judge(ctx context.Context, item Pair) ([]string, error) {
	var b strings.Builder
	b.WriteString("Texto-base:\n" + item.Context + "\n\nComando: " + item.Question + "\n")
	for i, a := range item.Alternatives {
		fmt.Fprintf(&b, "%c) %s\n", 'A'+i, a)
	}
	reply, err := v.Completer.CompleteJSON(ctx, v.Model, verifyInstructions, b.String(), verifySchema, true)
	if err != nil {
		return nil, err
	}
	var verdict struct {
		Julgamentos []struct {
			Letra   string `json:"letra"`
			Correta bool   `json:"correta"`
		} `json:"julgamentos"`
	}
	if err := json.Unmarshal([]byte(reply), &verdict); err != nil || len(verdict.Julgamentos) != Alternatives {
		return nil, fmt.Errorf("verifier reply: %v", err)
	}
	var correct []string
	for _, j := range verdict.Julgamentos {
		if j.Correta {
			correct = append(correct, j.Letra)
		}
	}
	return correct, nil
}
