Docs and one check script. One pass over the documentation after the split, plus the decision format Julia approved.

## Decisions as ADRs
- `docs/decisoes.md` is replaced by 12 numbered ADRs in `docs/decisions/` (MADR-style), with `template.md` and an index `README.md`. Superseded decisions (the `ml/` folder in the Logbook, the Go module idea) are their own ADRs. Copies of app decisions (RAG evaluation, app screens) are gone; the app's ADRs live in the Logbook.
- `src/check_decisions.py` runs first in `src/testes.sh` (so in CI) and fails on a missing field, a numbering gap or duplicate, a broken link, or an ADR missing from the index.
- `AGENTS.md` gets the ADR rule.

## Stale docs fixed
- `docs/specs/ml-track.md`: Airflow, the inference API, the dashboard and the bootstrap dataset leave the out-of-scope list (the course requires them); MQTT stays out. Old `ml/docs` paths fixed.
- `docs/plan.md`: status table updated to 2026-11-16 and paths fixed.
- `docs/memory.md`: marked as a 2026-11-08 snapshot, with pointers to the current docs.
- `docs/requisitos.md`: the decisions table now links the ADRs; the Compose row matches the current services.
- `README.md`, `docs/README.md`: repository name and a short map of the docs.

`docker compose run --rm testes` passes, including the ADR check.

## Remaining items from the docs audit

- `docs/specs/ml-track.md`: dataset is the 1,662 text-only questions from 2009–2025 with 2024 as the held-out test; derived questions are multiple-choice sibling items from `qwen3:14b` with a verifier; Random Forest added to the classifier and RF04; the format criterion and RF01/RF03/RF05 rows match.
- `docs/plan.md`: RF11 keeps the plan B (current instruction without the model, Logbook ADR 0030; also in ml-track, docs/README.md and ADR 0001); RF05 no longer has the folder-picker import and says the items are multiple choice; the RF06 contract points to `enemstudy.ModelFilter` instead of a fake.
- `README.md`: `enem-import -dir ../Logbook-ML/data/enem`, `install.sh` downloads the dataset only if missing, and all `log_run` kinds are listed.
- `docs/README.md`: `internal/ml/enemstudy` and `internal/ml/studystats` paths, `--folds`, and the bench output goes to `data/bench.json` and `data/evals/bench/`. Same fix in `docs/sr2-rehearsal.md`.
- `docs/requisitos.md`: the status table is marked as a 2026-11-11 snapshot, and Ollama is outside the Compose.
- `app/Dockerfile` and `src/Dockerfile` comments; a pre-migration note on the 2026-11-11 run's `NOTES.md`.

`docker compose run --rm testes` passes.
