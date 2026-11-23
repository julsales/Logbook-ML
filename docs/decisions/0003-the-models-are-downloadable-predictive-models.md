# 0003. The models are downloadable predictive models

- Status: Accepted
- Date: 2026-11-10

## Context

Migrated from `docs/decisoes.md` on 2026-11-16, when decisions moved to ADRs ([0011](0011-record-decisions-as-adrs.md)). Earlier wording is in the git history of the Logbook's `CONTEXT.md` and of `docs/decisoes.md`.

## Decision

- The ML track delivers **two predictive models** that the app user downloads: the **ENEM model** (the `questao_valida` classifier plus the text-only ENEM questions it checks against, RF04/RF06) and the **Socratic model** (Qwen3-1.7B fine-tuned with QLoRA, RF09–RF11). The app ships no dataset. How the app lists, downloads and uses them is decided in the Logbook (`docs/decisions/` there).
- Each model has an evaluation with and without it: the training (`src/enem/treino.py`) writes `enem-eval.json` for the ENEM model, and `src/socratic/avaliacao.py` compares the Socratic model with the base `qwen3:1.7b` ([0010](0010-the-socratic-model-evaluation-lives-here.md)).
- Both models are published on **Hugging Face** under Julia's account, because the app downloads without signing in and the repositories are private: the ENEM model as `enem-model.json.gz` in `julsales/logbook-enem-model` at a tag (packed by the Logbook's `enem-model-pack`), the Socratic model as the GGUF that Ollama pulls from `hf.co/julsales/logbook-socratic-qwen3-1.7b`. The MLflow version in Production is the one released (`src/mlflow/registry.py release`). Only Julia uploads.
