# 0013. Dataset generation lives here; the prompts are sourced here

- Status: Accepted
- Date: 2026-11-23

## Context

[0009](0009-only-training-lives-here-the-logbook-runs-the-models.md) left question generation in the Logbook (Go, `internal/ml/derived/`, run by `cmd/logbook-ml derive-*`), because the app has its own generator that creates questions on the fly. Generating the training dataset, however, is an ML task, and Julia asked on 2026-11-23 for the batch generation to live here, built directly from the prompts and checks the Logbook uses. The two generators have different jobs: this one creates the dataset and is where the prompts are researched and tested; the app's generator runs a version that already worked. Julia decided that a small difference between them is acceptable, so there is no shared prompt repository, submodule or parity test.

## Decision

- The batch generation of the training dataset is Python in `src/geracao/`: sampling of the base questions, the staged generator (questions, distractors, shuffle, deterministic checks, blind self-check) and the external verifier. It does not import or run any Logbook code.
- The checks are the same as the app's: the cited passage must exist in the support text, numeric answers go through the calculator and get distractors from typical calculation errors, no copied or repeated alternatives, no command cut mid-sentence, command and alternatives must agree, the command must test the skill of the area, and the verifier must find exactly the key correct.
- Models: generate with `qwen/qwen3-14b`, verify with `deepseek/deepseek-v4.1-flash-1017`, both through OpenRouter. The key is `OPENROUTER_API_KEY` or `OPENROUTER_KEY` in the environment or in `.env`, which git ignores; it is never printed or written.
- **This repository is the source of the prompts.** Prompt research and testing happen here. When a prompt improves, it is carried into the Logbook's generator by a pull request there, when wanted. Both repositories say this in their `AGENTS.md`.
- The Logbook's generator and its `derive-*` commands stay as they are for now. The existing batches (for example `lote-14b`) are not regenerated.

## Consequences

- The dataset can be regenerated from this repository alone, with Docker or plain Python, without Go or Ollama.
- The two generators can drift apart. That is accepted: this one is the reference for the dataset, and the app copies from it on purpose.
- The near-duplicate check on distractors uses `nomic-embed-text` through a local Ollama when one is running, and is skipped otherwise.
- Amends the part of 0009 that placed question generation in the Logbook; the rest of 0009 stands.
