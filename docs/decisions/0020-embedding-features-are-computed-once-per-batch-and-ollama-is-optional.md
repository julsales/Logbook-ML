# 0020. Embedding features are computed once per batch and Ollama is optional

- Status: Accepted
- Date: 2026-12-02

## Context

[0018](0018-the-main-pipeline-runs-with-one-command-from-data-input.md) made `docker compose up --build` the one command, and it started Ollama and pulled `nomic-embed-text` (about 270 MB) before the pipeline ran, even though both shipped batches already carry cached embedding features and training only reads them. A person with a weak PC cloning the repository would wait for a model download, and for hours of embedding work if a batch had no cache, to train a classifier that does not need either. A quick check on the shipped batches (logistic regression, grouped CV) gave a pooled ROC-AUC of 0.63 with only the 8 embedding features, 0.90 with only the 34 lexical ones and 0.90 with all 42, so the embeddings add nothing right now; inside the Python batch no group shows clear signal. Julia asked (2026-12-02, LOG-61) that training not need Ollama by default and that the report show which feature group matters.

## Decision

- **Ollama is an optional Compose profile.** `ollama` and `ollama-modelo` are in the `embeddings` profile and the `pipeline` service no longer depends on them. `docker compose up --build` never starts or downloads them. To compute features for a batch that lacks them: `docker compose --profile embeddings run --rm ollama-modelo`, then `docker compose run --rm pipeline`.
- **Embedding features are computed once, when a batch is created, and stored with it.** A batch's `features.jsonl` caches the 8 features per `itemId` with a `textSha` of the texts they depend on; training only reads them. A new batch must ship with `features.jsonl` complete. The two shipped batches do, and a test keeps it so.
- **The pipeline touches Ollama only for items without cached features.** If every item has them, Ollama is never called and need not exist. If some lack them and Ollama does not answer, the `atributos` step stops before computing or training anything, in plain Portuguese, saying how many items need it and the command that starts it.
- **`install.sh` and `serve.sh` are removed.** They were leftovers of the pre-Docker setup; the README says how to install and run Ollama for the Logbook steps that use it.
- **The report compares feature groups.** `validity-report.json` gets `featureGroups`: the chosen model trained on only the embedding features, only the lexical ones and all of them, with ROC-AUC in the grouped CV and on the 2024 test, pooled and inside each batch. The dashboard shows it in the Treino tab. It only reports: the exported model stays on all 42 features, and dropping the embeddings from the model would be a separate decision.

## Consequences

- A fresh clone trains with one command and no Ollama, no model download and no embedding compute; the `embeddings` profile is the only path that needs them.
- Adding a batch means producing its cached features once (Ollama, or the Logbook `classify-features`) and committing `features.jsonl` with it.
- This refines the consequence of 0018 that Compose pulls the Ollama image and the model on the first run: it no longer does. The rest of 0018 stands.
- If the comparison keeps showing that the embeddings add nothing, a later ADR can drop them from the model, the Go filter and the cached files.
