# AGENTS.md

Rules for anyone, person or coding agent, working in this repository.

## What lives here

This repository holds **only the training** of the Logbook ML track: data, Python training (`src/enem/`, `src/socratic/`), the evaluation of the models themselves (for example `src/socratic/avaliacao.py`), MLflow, the dashboard (`app/`), notebooks, Docker Compose and the course docs. Code the app runs (model inference, downloads, Socratic mode) and anything that needs the app's code stays in Go in [Logbook-Team/Logbook](https://github.com/Logbook-Team/Logbook); see its `docs/ml.md`. This repository must not depend on Logbook code.

The batch generation of the training dataset is here too (`src/geracao/`, Python), and **this repository is the source of the question-generation prompts** ([0013](docs/decisions/0013-dataset-generation-lives-here-prompts-are-sourced-here.md)): research and test prompts here, and carry a version that worked into the Logbook's own generator by a pull request there, when wanted. The two generators are allowed to differ.

## Decisions

- Every durable decision about training, data or evaluation is an ADR in `docs/decisions/`, copied from `docs/decisions/template.md` with the next number and listed in `docs/decisions/README.md` ([0011](docs/decisions/0011-record-decisions-as-adrs.md)).
- Never rewrite an accepted ADR. A decision that changes gets a new ADR, and the old one is marked `Superseded by` it.
- Decisions about the app itself belong in the Logbook's `docs/decisions/`, not here.
- `python3 src/check_decisions.py` (also run by `src/testes.sh` and CI) fails on a malformed, unindexed or misnumbered ADR.

## Git conventions

- Commit messages and pull request titles follow [Conventional Commits](https://www.conventionalcommits.org/) in English: `type(scope): summary`, imperative mood, lowercase type, no trailing period, subject up to about 72 characters. Types: `feat`, `fix`, `docs`, `refactor`, `test`, `build`, `ci`, `chore`, `perf`. Examples: `feat(socratic): add the with/without evaluation`, `fix(notebooks): rerun when sample runs exist`, `docs(plan): point RF10 to its issue`.
- Add a body when the why is not obvious from the subject: what changed and why, wrapped at 72 characters.
- Branch names are English and descriptive with a type prefix, such as `feat/`, `fix/` or `docs/`.
- Never use the name of an AI tool or coding agent in branch names, commit messages or pull request titles and descriptions, and do not add `Co-Authored-By`, "Generated with" or session-link trailers.
- Do not commit secrets (`.env`), large model weights, or local MLflow state (`mlruns/`).

## Checks before a pull request

- `docker compose run --rm testes` passes.
- Docs that describe a changed command or file are updated in the same change.
