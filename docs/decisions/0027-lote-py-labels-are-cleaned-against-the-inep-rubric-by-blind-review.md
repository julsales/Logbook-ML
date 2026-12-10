# 0027. The lote-py labels are cleaned against the Inep rubric by blind review

- Status: Accepted
- Date: 2026-12-08

## Context

The labels of [0024](0024-lote-py-labels-are-the-assistant-pre-labels-accepted-in-bulk-after-review.md) gave the filter almost no signal, even with the error-type flags of [0025](0025-error-type-flags-are-opt-in-and-training-only.md) and the solver of [0026](0026-the-llm-solver-signal-is-a-study-feature.md). Julia asked (2026-12-08) to fix the labels using the Inep as the standard, not real ENEM items as training data. The rubric is [`docs/inep-labeling-rubric.md`](../inep-labeling-rubric.md), built from the Inep *Guia de Elaboração e Revisão de Itens* and the *Matriz de Referência*. Its central rule: the key must be, unquestionably, the only correct alternative.

Two checks came first:

- **Solver calibration.** MiniMax M4 answered 100 official ENEM items correctly 97% of the time.
- **Inep pairs as training data.** Adding 97 of those items to training as reference pairs did not help (test AUC 0.62 either way).

Then a blind re-label of the 70 test items against the rubric agreed with the 0024 labels on only 53 of 70 (Cohen's kappa 0.45). Label noise was the bottleneck.

Julia added one error pattern to the rubric. An item built around the base question's correct alternative, instead of around the text, breaks `mesmo_conteudo`.

## Decision

- **Test (70 items).** Julia decided the 17 disagreements one by one. 13 labels change: 9 become invalid and 4 become valid. One of those, `0ce8404d957f`, also leaves the scope list.
- **Dev (293 items).** Corrections are applied in three steps:
  - 4 corrections came from items the solver had flagged. They were applied before the blind review.
  - Two independent blind reviews followed. Each read every dev item, the base question and the derived item, against the rubric, without seeing the current label. Where both changed a label the same way, the change is applied.
  - Where only one review disagreed with the current label, a third blind review broke the tie. Items it rated low-confidence went to Julia, who decided each one: 2 valid, 4 invalid.
- **Julia's scope decision wins.** 4 scope-audit items that both reviews would make valid stay invalid, because Julia marked every scope item as bad. The one scope item she reviewed and confirmed as valid, `7ddb40cdd143`, leaves the scope list. One item corrected to invalid by the single review of 0024, `50adcd6d6716`, becomes valid, since both blind reviews agree.
- **Corrections stay data.** As in 0024, the changes live in `data/labeling/lote-py/correcoes-revisao.json`, each with its reason. Corrections now also apply to pilot items.
- **Result.** `lote-py` has 363 items with features: 221 valid and 142 invalid (dev 175/118, test 46/24). This replaces the 249/114 count of 0024.

## Consequences

- **Retraining on the final labels.** Grouped 5-fold CV on dev, holdout on the 2024 test set, ROC-AUC with a 95% interval:

  | Features | CV | Test |
  |---|---|---|
  | Text only | 0.49 | 0.56 |
  | + solver | 0.56 | 0.56 (0.42 to 0.70) |
  | + solver and flags | 0.63 | 0.61 (0.43 to 0.76) |
  | Area × batch prior | 0.47 | 0.57 |

  The filter does not work: no configuration beats the area prior on the test set by more than its interval, and text features alone do not separate valid from invalid items. The dominant error, two defensible alternatives, is only visible to someone who solves the item.
- **Why an earlier figure was higher.** An intermediate run reported CV 0.67. Its 4 dev fixes came from solver-flagged items, so that number was biased toward the solver. That is why the rest of dev was reviewed blind.
- **The labels are still not two-human labels.** They are human-decided where the reviews disagreed and review-decided elsewhere. Reports must say so.
- **Freeze for the course delivery.** Julia decided (2026-12-08) to keep the model as it stands for the delivery on 2026-12-11. More labels and a stronger solver remain the next steps (LOG-69).
