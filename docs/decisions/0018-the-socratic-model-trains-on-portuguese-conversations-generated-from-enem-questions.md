# 0018. The Socratic model trains on Portuguese conversations generated from ENEM questions

- Status: Accepted
- Date: 2026-11-24

## Context

[0001](0001-machine-learning-track-scope-sr1-revision.md) planned to fine-tune Qwen3-1.7B on role-inverted SocraticChat (`facat/Socratic`). A first QLoRA run on the team laptop (RTX 4050, 6 GB) fit in memory but lost to the base model in the with/without evaluation: 0.0% valid turns against 68.3%. SocraticChat is English general chat with no note document, while the app prompt is Portuguese and grounded on a note, so the model answered in English 80% of the time and asked generic questions. Julia decided to generate the training data instead.

## Decision

- The training data are Portuguese Socratic conversations generated with DeepSeek V4.1 Flash (OpenCode Go), one per ENEM question, shown to the tutor the way the app shows it (system prompt, Socratic instruction, student message and the question as the note document). `src/socratic/gerar_dialogos.py` builds them.
- A conversation is kept only if it passes the evaluation's own checks (one question per tutor turn, no revealed answer, Portuguese, tied to the question). Questions from 2024, the evaluation year, are never used.
- The English SocraticChat path (preparation script, plausibility sheet and gate, its data statistics and the first frozen evaluation) was removed. The plausibility gate of the Model Registry (`src/mlflow/registry.py`) and the app panels still refer to it and need a new criterion.

## Consequences

- The Socratic model trains on 6 GB in about 50 minutes and the whole recipe fits in the README.
- The evaluation heuristics both filter the training data and score the model, so a high synthetic score is expected; the blind human rating is the result that counts.
- Lessons from the failed attempt: check the language and the prompt format of a public dataset against the app before training on it, and run a short with/without evaluation before spending a long training run.
