package derived

import (
	"context"
	"strings"
	"testing"
)

type verdictCompleter struct{ correct map[string]string } // question -> letters judged correct

func (v verdictCompleter) CompleteJSON(_ context.Context, _, _, document string, _ any, _ bool) (string, error) {
	letters := ""
	for q, l := range v.correct {
		if strings.Contains(document, q) {
			letters = l
		}
	}
	var parts []string
	for _, l := range "ABCDE" {
		parts = append(parts, `{"letra":"`+string(l)+`","correta":`+map[bool]string{true: "true", false: "false"}[strings.ContainsRune(letters, l)]+`,"motivo":"x"}`)
	}
	return `{"julgamentos":[` + strings.Join(parts, ",") + `]}`, nil
}

func pair(q, key string) Pair {
	return Pair{Question: q, Key: key, Alternatives: []string{"a", "b", "c", "d", "e"}, Context: "texto", Signals: &Signals{}}
}

func TestVerifyKeepsOnlyItemsWithExactlyTheKeyCorrect(t *testing.T) {
	g := Generation{FormatValid: true,
		Pairs: []Pair{pair("certa", "B"), pair("duas", "A"), pair("errada", "C")},
		Rejected: []Rejected{
			{Pair: pair("resgatada", "D"), Reason: "self-check chose another letter"},
			{Pair: pair("repetida", "E"), Reason: "repeated alternative"},
		}}
	v := Verifier{Model: "deepseek", Completer: verdictCompleter{map[string]string{"certa": "B", "duas": "AC", "errada": "D", "resgatada": "D", "repetida": "E"}}}
	got, err := v.Verify(context.Background(), g)
	if err != nil {
		t.Fatal(err)
	}
	var kept []string
	for _, p := range got.Pairs {
		kept = append(kept, p.Question)
		if p.Signals.Verifier != "deepseek" {
			t.Fatalf("pair %q lacks the verifier signal", p.Question)
		}
	}
	if strings.Join(kept, ",") != "certa,resgatada" {
		t.Fatalf("kept = %v, want certa and the self-check item the verifier rescued", kept)
	}
	reasons := map[string]string{}
	for _, r := range got.Rejected {
		reasons[r.Question] = r.Reason
	}
	if reasons["duas"] != "verifier found 2 correct alternatives" || reasons["errada"] != "verifier disagrees with the key" || reasons["repetida"] != "repeated alternative" {
		t.Fatalf("reasons = %v", reasons)
	}
}
