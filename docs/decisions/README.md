# Decisions

Architecture Decision Records (ADRs) for the ML training: one file per durable decision, numbered in order. The format is in [`template.md`](template.md) and the rules are in [0011](0011-record-decisions-as-adrs.md).

- A new decision is a new file. An accepted decision is never rewritten; a later ADR supersedes it.
- `python3 src/check_decisions.py` checks the fields, the numbering, the links and this index; it runs in `src/testes.sh` and in CI.

Decisions about the app itself (screens, downloads, Socratic mode, RAG evaluation) are in the [Logbook's `docs/decisions/`](https://github.com/Logbook-Team/Logbook/tree/main/docs/decisions).

| ADR | Decision | Date | Status |
| --- | --- | --- | --- |
| [0001](0001-machine-learning-track-scope-sr1-revision.md) | Machine Learning track scope (SR1 revision) | 2026-10-20 | Accepted |
| [0002](0002-ml-work-that-is-not-app-code-lives-in-ml-of-the-logbook.md) | ML work that is not app code lives in ml/ of the Logbook | 2026-11-10 | Superseded |
| [0003](0003-the-models-are-downloadable-predictive-models.md) | The models are downloadable predictive models | 2026-11-10 | Accepted |
| [0004](0004-derived-questions-are-multiple-choice.md) | Derived questions are multiple choice | 2026-11-10 | Accepted |
| [0005](0005-course-specification-for-the-ml-project.md) | Course specification for the ML project | 2026-11-11 | Accepted |
| [0006](0006-enem-dataset-merged-from-2009-to-2025-2024-stays-the-test.md) | ENEM dataset merged from 2009 to 2025; 2024 stays the test | 2026-11-11 | Accepted |
| [0007](0007-derived-questions-are-sibling-items-generated-with-qwen3-14b.md) | Derived questions are sibling items generated with qwen3:14b and checked by a verifier | 2026-11-11 | Accepted |
| [0008](0008-the-app-s-ml-code-is-a-go-module-in-this-repository.md) | The app's ML code is a Go module in this repository | 2026-11-16 | Superseded |
| [0009](0009-only-training-lives-here-the-logbook-runs-the-models.md) | Only training lives here; the Logbook runs the models | 2026-11-16 | Accepted |
| [0010](0010-the-socratic-model-evaluation-lives-here.md) | The Socratic model evaluation lives here | 2026-11-16 | Accepted |
| [0011](0011-record-decisions-as-adrs.md) | Record decisions as ADRs | 2026-11-16 | Accepted |
| [0012](0012-conventional-commits-in-english.md) | Conventional Commits in English | 2026-11-16 | Accepted |
| [0013](0013-dataset-generation-lives-here-prompts-are-sourced-here.md) | Dataset generation lives here; the prompts are sourced here | 2026-11-23 | Accepted |
| [0014](0014-labeling-and-sampling-commands-live-here.md) | Labeling and sampling commands live here | 2026-11-24 | Accepted |
| [0015](0015-silver-labels-only-test-the-pipeline.md) | Silver labels only test the pipeline | 2026-11-23 | Accepted |
| [0016](0016-the-app-serves-the-best-of-n-candidates-with-a-fallback-to-the-original-question.md) | The app serves the best of N candidates, with a fallback to the original question | 2026-11-24 | Accepted |
| [0017](0017-the-classifier-compares-six-families-against-an-area-and-batch-prior.md) | The classifier compares six families against an area and batch prior | 2026-11-24 | Accepted |
| [0018](0018-the-main-pipeline-runs-with-one-command-from-data-input.md) | The main pipeline runs with one command and reads its data from data/input | 2026-12-02 | Accepted |
| [0019](0019-the-filter-learns-the-judges-full-label.md) | The filter learns the judge's full label | 2026-12-02 | Accepted |
| [0020](0020-the-demo-plan-b-pack-is-generated-offline-by-qwen3-14b.md) | The demo plan B pack is generated offline by qwen3-14b | 2026-12-02 | Accepted |
| [0021](0021-embedding-features-are-computed-once-per-batch-and-ollama-is-optional.md) | Embedding features are computed once per batch and Ollama is optional | 2026-12-02 | Accepted |
| [0022](0022-an-unchanged-model-keeps-its-registry-version-and-inference-waits-for-production.md) | An unchanged model keeps its Registry version, and inference waits for Production | 2026-12-05 | Accepted |
| [0023](0023-assistant-pre-labels-are-suggestions-that-a-human-confirms.md) | Assistant pre-labels are suggestions that a human confirms | 2026-12-07 | Accepted |
| [0024](0024-lote-py-labels-are-the-assistant-pre-labels-accepted-in-bulk-after-review.md) | The lote-py labels are the assistant pre-labels, accepted in bulk after review | 2026-12-08 | Accepted |
| [0025](0025-error-type-flags-are-opt-in-and-training-only.md) | Error-type flags are opt-in and training-only | 2026-12-08 | Accepted |
| [0026](0026-the-llm-solver-signal-is-a-study-feature.md) | The LLM solver signal is a study feature | 2026-12-08 | Accepted |
| [0027](0027-lote-py-labels-are-cleaned-against-the-inep-rubric-by-blind-review.md) | The lote-py labels are cleaned against the Inep rubric by blind review | 2026-12-08 | Accepted |
| [0028](0028-sqlite-is-the-database-no-postgres.md) | SQLite is the database, with no Postgres service | 2026-12-08 | Accepted |
| [0029](0029-the-filter-reads-a-local-llm-judge-paired-with-the-generator.md) | The filter reads a local LLM judge paired with the generator | 2026-12-08 | Accepted |
| [0030](0030-the-socratic-model-trains-on-portuguese-conversations-generated-from-enem-questions.md) | The Socratic model trains on Portuguese conversations generated from ENEM questions | 2026-11-24 | Accepted |
| [0031](0031-the-socratic-model-answers-in-the-language-the-student-writes.md) | The Socratic model answers in the language the student writes | 2026-12-08 | Accepted |
