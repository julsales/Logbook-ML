# 0016. The app serves the best of N candidates, with a fallback to the original question

- Status: Accepted
- Date: 2026-11-24

## Context

The spec says each base question produces three derived questions and that questions rejected by the classifier are filtered before the quiz (RF06). It did not say what the app does with the three candidates or with a rejection. Filtering one candidate at a time has a cost: with a threshold that keeps recall of invalid questions at 0.8, the silver model rejects about 64% of the candidates, so the student would often get nothing. Julia asked (2026-11-24) for the serving design to be written down.

## Decision

- **Best-of-N.** For one base question the app generates N candidates (N = 3 by the spec), computes each candidate's features, and asks the classifier for P(invalid). It serves the candidate with the lowest P(invalid).
- **Threshold.** The chosen candidate is served only if its P(invalid) is below the model's threshold, the one the training picks from development out-of-fold scores so that invalid-class recall is at least 0.8.
- **Fallback.** If even the best candidate is at or above the threshold, the app serves the original ENEM question, which is a real, human-written question with an answer key. The student never gets an unchecked generated question.
- **Without the model.** When the ENEM model is not installed, the app keeps its current behaviour: it serves a generated candidate without filtering, which is also the "without the model" condition of the evaluation.
- **Evaluation.** `src/enem/avaliar_filtro.py` reports, per area and per batch, the rate of valid questions among a random candidate (without the model), among the best candidate (with it), the fallback rate and the rate of valid questions the student sees when the original counts as valid. Confidence intervals come from a bootstrap over base questions.

## Consequences

- The student sees a generated question only when the model approves it, and a real ENEM question otherwise, so quality does not depend on one lucky candidate.
- Best-of-N needs three generations per base question, which the spec already requires; it adds N classifier calls, which are cheap.
- The 3 candidates of a base question share the same text and answer, so their features are correlated. The evaluation therefore resamples base questions, not candidates.
- The classifier uses lexical features of the question text ([0017](0017-the-classifier-compares-six-families-against-an-area-and-batch-prior.md)). The Go app only computes the 8 embedding features today, so serving a model with the full feature set needs those features ported to `internal/ml` with a parity test.
