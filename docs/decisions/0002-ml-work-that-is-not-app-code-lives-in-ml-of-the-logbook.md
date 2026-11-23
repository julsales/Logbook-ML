# 0002. ML work that is not app code lives in ml/ of the Logbook

- Status: Superseded by [0009](0009-only-training-lives-here-the-logbook-runs-the-models.md)
- Date: 2026-11-10

## Context

Migrated from `docs/decisoes.md` on 2026-11-16, when decisions moved to ADRs ([0011](0011-record-decisions-as-adrs.md)). Earlier wording is in the git history of the Logbook's `CONTEXT.md` and of `docs/decisoes.md`.

## Decision

- Everything about the ML track that is not app code (training, MLflow, dashboard, data, docs and the offline CLI) lives in the `ml/` folder of the Logbook repository, replacing an earlier separate `logbook-ml` repository.
