# 0023. Assistant pre-labels are suggestions that a human confirms

- Status: Accepted
- Date: 2026-12-07

## Context

The pilot review (60 items labeled by both raters and by the AI judge, PR #74) showed three things. Rater A is the more reliable one, rater B over-flags copying and key problems, and the AI judge (`tencent/hy4-flash`) is blind to what matters most for validity: copied answers, cut commands, the skill of the area and independence. Julia decided (2026-12-07) that the judge stops being a reference, that A's pilot labels stay as they are, that B's pilot labels get a calibrated copy, and that the assistant pre-labels the remaining items of `lote-py` so that she only confirms or corrects each one.

## Decision

- **Final labels are human.** A pre-label never counts as a label: it lives in `pre_*` columns and the label columns stay blank until a person accepts or answers in the labeling app. Only the label columns are read by `rotulagem.py`, `label-agreement` and `label-merge`.
- Every pre-label carries a one-line reason (`pre_motivo`) and an `origem` column, so the reviewer sees what was suggested and why before deciding. The app shows both and has one action per item to accept the suggestion (key `A`); there is no "accept all".
- Pre-labels follow rater A's style, plus the real catches rater B made (duplicate correct answers, answers copied from the text, cut commands, answers given away in the stem).
- `data/labeling/lote-py/pre-rotulos.csv` holds the 306 items outside the pilot. `data/labeling/lote-py/pilot-b-calibrado.csv` is a separate, calibrated copy of B's pilot labels (the original `pilot-b.csv` is untouched), with the reason for each change in `pre_motivo`.
- The AI judge's labels are not a reference for quality. Silver labels keep their narrow role from [0015](0015-silver-labels-only-test-the-pipeline.md): testing the pipeline until human labels exist.

## Consequences

- The training pipeline still reads the judge's silver files (see [0018](0018-the-main-pipeline-runs-with-one-command-from-data-input.md) and [0019](0019-the-filter-learns-the-judges-full-label.md)), so they are not deleted here. Removing them takes a follow-up that points the pipeline, its tests, the dashboard and the API at human-confirmed `labelled.jsonl`.
- Julia's confirmation of 306 items is the cost of getting a second human-quality labeling without a second rater.
