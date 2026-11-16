# 0006. ENEM dataset merged from 2009 to 2025; 2024 stays the test

- Status: Accepted
- Date: 2026-11-11

## Context

Julia decided to merge more ENEM editions to have more data. Migrated from `docs/decisoes.md` on 2026-11-16, when decisions moved to ADRs ([0011](0011-record-decisions-as-adrs.md)). Earlier wording is in the git history of the Logbook's `CONTEXT.md` and of `docs/decisoes.md`.

## Decision

- Development is 2009–2017, 2022, 2023 and 2025; test is 2024, the single held-out edition. The proposal's split was 2022–2023 for development and 2024 as a later time window; with 2025 in development, 2024 is a held-out edition, not a later window.
- The merged dataset comes from `maritaca-ai/enem`, `rlimazzz/enem-2025-*-multimodal` and `eduagarcia/enem_challenge`, each record with an explicit area (`src/enem/enem_dataset.py`).
