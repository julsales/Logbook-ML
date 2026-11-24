# 0014. Labeling and sampling commands live here

- Status: Accepted
- Date: 2026-11-24

## Context

[0013](0013-dataset-generation-lives-here-prompts-are-sourced-here.md) moved the batch generation of the training dataset here. The commands that surround it were still in the Logbook's `cmd/logbook-ml` (Go): `derive-sample` (draw the base questions), `derive-report` (format, diversity and latency per model), `label-export` (blind sheets), `label-agreement` (Cohen's kappa) and `label-merge` (final `questao_valida` dataset). They work on the dataset, not on app behavior, so Julia asked on 2026-11-24 for them to live here too.

## Decision

- `src/geracao/amostra.py` replaces `derive-sample`, with per-area quotas, and `geracao.py relatorio` replaces `derive-report` (it also prints format, diversity and latency per model against the RF02 targets).
- `src/geracao/rotulagem.py` replaces `label-export`, `label-agreement` and `label-merge`. File formats are unchanged (`items.jsonl`, `sheet-<name>.csv`, `pilot-<name>.csv`, `labelled.jsonl`), so the labeling app and the Logbook's `classify-features` keep reading them. Item ids and `items.jsonl` are identical to what the Go command produced for the same inputs; only the random row order differs, because Python's generator is not Go's.
- `classify-features` stays in the Logbook: it must compute the features with the same `validity.PairFeatures` and embedder the app uses at run time, and a second implementation would drift.

## Consequences

- Sampling, generation, verification, labeling and agreement are all one Python, standard-library-only toolchain in this repository.
- The Logbook keeps the RAG evaluation, `bench`, the ENEM import and retrieval commands, `classify-features` and `enem-model-pack`.
- Sheets exported by the old Go command still work with the Python agreement and merge commands, and the other way around.
