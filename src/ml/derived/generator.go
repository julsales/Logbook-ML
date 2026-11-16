package derived

import (
	"context"
	"time"

	"github.com/Logbook-Team/Logbook-ML/src/ml/enem"
)

// Completer sends trusted instructions plus a delimited document to a local model.
type Completer interface {
	Complete(ctx context.Context, modelID, instructions, document string) (string, error)
}

// Generator asks a local model for derived questions and checks the result.
type Generator struct {
	Completer Completer
	Now       func() time.Time
	// Timeout bounds one generation (0 = none). A timed-out generation is
	// recorded as a model failure so one stalled request cannot hold the batch.
	Timeout time.Duration
}

// Generate runs one model on one base question. A model or format failure is
// recorded in the Generation (it counts against the format metric), and so is
// hitting Timeout; only cancelling ctx and unusable base questions return an
// error.
func (g Generator) Generate(ctx context.Context, base enem.Question, split, model string) (Generation, error) {
	document, err := Document(base)
	if err != nil {
		return Generation{}, err
	}
	now := g.Now
	if now == nil {
		now = time.Now
	}

	result := Generation{BaseID: base.ID, Split: split, Area: string(base.Area), Model: model, Synthetic: true}
	callCtx := ctx
	if g.Timeout > 0 {
		var cancel context.CancelFunc
		callCtx, cancel = context.WithTimeout(ctx, g.Timeout)
		defer cancel()
	}
	started := now()
	reply, err := g.Completer.Complete(callCtx, model, Instructions(), document)
	result.Seconds = now().Sub(started).Seconds()
	if ctxErr := ctx.Err(); ctxErr != nil {
		return Generation{}, ctxErr
	}
	if callCtx.Err() != nil {
		result.FormatError = "timeout"
		return result, nil
	}
	if err != nil {
		result.FormatError = "model error"
		return result, nil
	}
	pairs, err := ParseReply(reply)
	if err != nil {
		result.FormatError = err.Error()
		return result, nil
	}
	result.Pairs = pairs
	result.FormatValid = true
	result.Diverse = Diverse(pairs)
	return result, nil
}
