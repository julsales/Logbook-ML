package validity

import (
	"context"

	"github.com/Logbook-Team/logbook-ml/src/ml/derived"
	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
)

// Decision is the RF06 filter outcome stored with each derived question.
type Decision string

const (
	DecisionApproved   Decision = "approved"
	DecisionRejected   Decision = "rejected"
	DecisionUnfiltered Decision = "unfiltered" // no classifier or no embeddings
)

// Verdict is the filter result for one derived pair.
type Verdict struct {
	Decision Decision
	PInvalid float64 // P(invalid); 0 when Unfiltered
	Model    string  // classifier "family params"; "" when Unfiltered
}

// Filter drops derived questions the exported classifier marks invalid
// before they reach the quiz or become flashcards (RF06).
type Filter struct {
	classifier *Classifier
	embedder   Embedder
}

// NewFilter returns a filter; a nil classifier leaves every pair Unfiltered.
func NewFilter(classifier *Classifier, embedder Embedder) *Filter {
	return &Filter{classifier: classifier, embedder: embedder}
}

// Check returns one verdict per pair, in the order of pairs. A missing
// classifier or a failed embedding leaves every pair Unfiltered so the quiz
// is never blocked; only context cancellation returns an error.
func (f *Filter) Check(ctx context.Context, base enem.Question, pairs []derived.Pair) ([]Verdict, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	verdicts := make([]Verdict, len(pairs))
	for i := range verdicts {
		verdicts[i].Decision = DecisionUnfiltered
	}
	if f.classifier == nil || f.classifier.model() == nil || f.embedder == nil || len(pairs) == 0 {
		return verdicts, nil
	}
	features, err := PairFeatures(ctx, f.embedder, base, pairs)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		return verdicts, nil
	}
	model := f.classifier.ID()
	for i, x := range features {
		invalid, p := f.classifier.Invalid(x)
		verdicts[i] = Verdict{Decision: DecisionApproved, PInvalid: p, Model: model}
		if invalid {
			verdicts[i].Decision = DecisionRejected
		}
	}
	return verdicts, nil
}
