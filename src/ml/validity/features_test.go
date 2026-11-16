package validity

import (
	"context"
	"slices"
	"testing"

	"github.com/Logbook-Team/logbook-ml/src/ml/derived"
	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
	"github.com/Logbook-Team/logbook-ml/src/ml/vec"
)

// vectorEmbedder returns a fixed vector per text, [1 1] for unknown texts.
type vectorEmbedder struct {
	vectors map[string][]float32
	err     error
	calls   [][]string
}

func (e *vectorEmbedder) Embed(_ context.Context, model string, texts []string) ([][]float32, error) {
	if model != vec.EmbedModel {
		panic("unexpected embed model " + model)
	}
	e.calls = append(e.calls, texts)
	if e.err != nil {
		return nil, e.err
	}
	out := make([][]float32, len(texts))
	for i, text := range texts {
		out[i] = []float32{1, 1}
		if v, ok := e.vectors[text]; ok {
			out[i] = v
		}
	}
	return out, nil
}

func filterBase() enem.Question {
	return enem.Question{ID: "b1", Stem: "Enunciado", Alternatives: []string{"x", "certa", "y", "z", "w"}, AnswerKey: "B"}
}

func TestPairFeaturesEmbedsDistinctTextsOnceAndKeepsPairOrder(t *testing.T) {
	embedder := &vectorEmbedder{vectors: map[string][]float32{"certa": {1, 0}, "errada": {0, 1}}}
	pairs := []derived.Pair{{Question: "Q?", Answer: "certa"}, {Question: "Q?", Answer: "errada"}}
	features, err := PairFeatures(context.Background(), embedder, filterBase(), pairs)
	if err != nil {
		t.Fatal(err)
	}
	if len(embedder.calls) != 1 {
		t.Fatalf("embed calls = %d, want 1", len(embedder.calls))
	}
	sent := slices.Clone(embedder.calls[0])
	slices.Sort(sent)
	if len(slices.Compact(sent)) != len(embedder.calls[0]) {
		t.Fatalf("embedded duplicate texts: %q", embedder.calls[0])
	}
	if len(features) != 2 || len(features[0]) != len(FeatureNames) {
		t.Fatalf("features = %v", features)
	}
	// cos_answer_correct: the first answer is the key, the second is orthogonal to it.
	if features[0][1] < 0.99 || features[1][1] > 0.01 {
		t.Fatalf("cos_answer_correct = %v, %v", features[0][1], features[1][1])
	}
}
