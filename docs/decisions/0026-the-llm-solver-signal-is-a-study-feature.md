# 0026. The LLM solver signal is a study feature

- Status: Accepted
- Date: 2026-12-08

## Context

On the human-reviewed labels of `lote-py` ([0024](0024-lote-py-labels-are-the-assistant-pre-labels-accepted-in-bulk-after-review.md)), the validity filter has no signal, with or without the error-type flags of [0025](0025-error-type-flags-are-opt-in-and-training-only.md). More than half of the 114 invalid items fail `resposta_unica`: the key is wrong, or two alternatives can be defended. No text feature measures that. A learning curve on 25%, 50%, 75% and 100% of dev stays flat between 0.51 and 0.54 ROC-AUC, so more items with the same features would not help. Julia approved (2026-12-08, Linear LOG-69) asking a stronger model to answer each item, and chose MiniMax M4 on her OpenCode Go plan.

## Decision

- `src/enem/resolvedor.py rodar --lote <pasta> --modelo <id>` sends each item to an OpenAI-compatible model: the base text without its original command, the new command and the five alternatives, never the key. The model says which alternatives are correct and which one it picks. Answers go to `resolvedor.jsonl` in the batch folder, one line per item, written as they arrive so a stopped run resumes.
- `ATRIBUTOS_RESOLVEDOR=1` appends 5 features from that file: `res_acerta_chave`, `res_chave_correta`, `res_n_corretas`, `res_outra_correta`, `res_sem_resposta`. The run fails if a batch has no `resolvedor.jsonl`.
- **It is a study feature.** The app does not call the solver, so a model trained with it, or with the flags of 0025, is registered without a stage: the registry step skips the Staging rule for these runs. Production is still a person's decision.
- For `lote-py` the answers came from MiniMax M4 through OpenCode Go, 3 workers. 361 of 363 items are answered; 2 returned empty and count as `res_sem_resposta = 1`.

## Consequences

- The signal is weak but real. Alone, "the solver disagrees with the key or does not mark exactly one alternative" fires on 56 items: 33 of them are invalid (59%, against a 31% invalid rate), and it catches 33 of the 112 answered invalid items (29%).
- Trained with it, the grouped-CV ROC-AUC with all features goes from 0.55 to 0.58 (KNN) and 0.59 with the flags as well (logistic regression); 2024 test 0.59 in both, with a 95% interval of about 0.43 to 0.74. The area prior stays at 0.50. This is still far from a usable filter (the selected models reject 63% to 80% of the test items).
- The answers depend on the model and the date; rerunning with another model needs a new `resolvedor.jsonl` and is not comparable line by line.
- Next steps (LOG-69): more human labels, a stronger or second solver, and the matrix skill of each base question.
