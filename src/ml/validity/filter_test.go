package validity

import (
	"context"
	"errors"
	"testing"

	"github.com/Logbook-Team/Logbook-ML/src/ml/derived"
)

var filterPairs = []derived.Pair{
	{Question: "Qual é a resposta?", Answer: "certa"},
	{Question: "Qual é a resposta?", Answer: "errada"},
	{Question: "E agora?", Answer: "certa"},
}

func keyEmbedder() *vectorEmbedder {
	return &vectorEmbedder{vectors: map[string][]float32{"certa": {1, 0}, "errada": {0, 1}}}
}

func TestFilterRejectsWhatTheClassifierMarksInvalidInPairOrder(t *testing.T) {
	classifier := answerKeyTree()
	verdicts, err := NewFilter(&classifier, keyEmbedder()).Check(context.Background(), filterBase(), filterPairs)
	if err != nil {
		t.Fatal(err)
	}
	want := []Verdict{
		{Decision: DecisionApproved, PInvalid: 0.1, Model: "decision_tree depth=1"},
		{Decision: DecisionRejected, PInvalid: 0.9, Model: "decision_tree depth=1"},
		{Decision: DecisionApproved, PInvalid: 0.1, Model: "decision_tree depth=1"},
	}
	if len(verdicts) != len(want) {
		t.Fatalf("verdicts = %+v", verdicts)
	}
	for i := range want {
		if verdicts[i] != want[i] {
			t.Fatalf("verdict %d = %+v, want %+v", i, verdicts[i], want[i])
		}
	}
}

func TestFilterLeavesPairsUnfilteredWithoutModelOrEmbeddings(t *testing.T) {
	classifier := answerKeyTree()
	cases := map[string]*Filter{
		"no classifier":    NewFilter(nil, keyEmbedder()),
		"empty classifier": NewFilter(&Classifier{}, keyEmbedder()),
		"no embedder":      NewFilter(&classifier, nil),
		"embed fails":      NewFilter(&classifier, &vectorEmbedder{err: errors.New("ollama down")}),
	}
	for name, filter := range cases {
		verdicts, err := filter.Check(context.Background(), filterBase(), filterPairs)
		if err != nil {
			t.Fatalf("%s: err = %v, want nil", name, err)
		}
		if len(verdicts) != len(filterPairs) {
			t.Fatalf("%s: %d verdicts, want %d", name, len(verdicts), len(filterPairs))
		}
		for _, v := range verdicts {
			if v != (Verdict{Decision: DecisionUnfiltered}) {
				t.Fatalf("%s: verdict = %+v, want Unfiltered", name, v)
			}
		}
	}
}

func TestFilterReturnsOnlyContextCancellation(t *testing.T) {
	classifier := answerKeyTree()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	for name, filter := range map[string]*Filter{
		"with model":    NewFilter(&classifier, keyEmbedder()),
		"without model": NewFilter(nil, nil),
	} {
		if _, err := filter.Check(ctx, filterBase(), filterPairs); !errors.Is(err, context.Canceled) {
			t.Fatalf("%s: err = %v, want context.Canceled", name, err)
		}
	}
}
