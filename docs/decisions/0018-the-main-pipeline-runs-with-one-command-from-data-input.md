# 0018. The main pipeline runs with one command and reads its data from data/input

- Status: Accepted
- Date: 2026-12-02

## Context

The course requires the whole solution to come up with a single Docker Compose command, and Julia asked (2026-12-01) that the main ML pipeline be one command, that the dashboard reflect the data it produced, and that changing the data be simple. Before this, `docker compose up` started the services but did not train; training was a separate command that needed `data/features.jsonl`, which only the Go CLI of the Logbook (with Ollama) could write, and the silver run was five commands with hand-written paths.

## Decision

- **One command.** `docker compose up --build` starts MLflow, the inference API, Airflow and the dashboard, and runs `src/pipeline/run.py` next to them (data, features, training and search, evaluation, MLflow, Model Registry, publish, inference). The dashboard is up from the start and shows the run in progress. `docker compose run --rm pipeline` runs just the pipeline; `python3 src/pipeline/run.py` runs it without Docker. Each step also runs alone with `--passo`, which is what the Airflow DAG `treino_enem` does, one task per step.
- **Data enters through `data/input/`.** Each subfolder is a batch with `labelled.jsonl` (or `labelled-silver.jsonl`) and `base-questions.jsonl`. To train on other data, replace or add folders there, or point `INPUT_DIR` elsewhere, and run the same command. Nothing else is configured.
- **Features are computed here.** The 8 embedding features are computed in Python (`src/enem/embeddings.py`, a port of `internal/ml/validity/features.go` using Ollama's `nomic-embed-text`) and the 34 lexical ones by `atributos_lexicais.py`. A batch's `features.jsonl` caches the embedding features by item id, so only new items call Ollama; `invalid` always comes from the current labels, never from the cache. `python3 src/enem/embeddings.py verificar <batch>` compares the Python result with features the Go CLI wrote.
- **Safe runs.** A run works only in `data/.work/<run>/`. The last step, `publish`, replaces the results in `data/` and runs only if every step before it succeeded; a failed run leaves the last complete run untouched. While it runs the pipeline writes `data/pipeline-status.json` (current step, state of each step, error) and `data/pipeline-run.log`, which the dashboard refreshes every few seconds; when the run ends the dashboard reloads its tabs with the new results.
- **Labels never mix.** A run refuses batches whose `labelSource` differs (silver and human). Silver runs stay marked as a pipeline test (ADR 0015), reach Staging at most, and the API falls back to the file model.
- **The dashboard reads the run.** `data/pipeline-run.json` (written at publish) (run id, batches and hashes, label source, steps and times) and the reports of `data/` are what the dashboard shows as "last run"; it also reads the API (`/predictions`, `/health`) and shows the Best-of-N result.
- **MLflow has three experiments for the comparison.** Besides the run the Registry uses (`logbook-modelo-enem`), each run logs `logbook-enem-baseline`, `logbook-enem-comparacao` and `logbook-enem-hiperparametros`.

- **Training can be skipped.** `TREINAR=0` (environment or `.env`) or `--sem-treino` makes `run.py` exit without touching `data/` or the Registry, so the stack comes up with the last complete run and model. `docker compose up --build no-training` does the same by starting only the services (the `no-training` profile service depends on the dashboard, MLflow, API and Airflow, not on the pipeline or Ollama). Both are plain Docker Compose, so they work the same on Windows, macOS and Linux; no Makefile or shell script. `docker compose up --build` stays the official one command. The default stays "train everything".

## Consequences

- A fresh clone produces results and a populated dashboard with one command, from the batches committed in `data/input/` (the two silver batches that used to be in `data/silver/`).
- The Go CLI is no longer needed to train; it stays the source of the app-side features and the parity check between the two implementations.
- Docker Compose pulls the Ollama image and `nomic-embed-text` (about 270 MB) on the first run, even when every item already has cached features.
