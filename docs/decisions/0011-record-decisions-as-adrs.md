# 0011. Record decisions as ADRs

- Status: Accepted
- Date: 2026-11-16

## Context

`docs/decisoes.md` mixed current decisions with history and copies of app decisions. Julia approved ADRs with a template, a rule in `AGENTS.md` and a CI check (2026-11-16).

## Decision

- Every durable decision about training, data or evaluation is an Architecture Decision Record in `docs/decisions/`, in the format of [`template.md`](template.md): a numbered file `NNNN-short-title.md` with Status, Date, Context and Decision.
- A new decision is a new ADR. An accepted ADR is never rewritten: the new ADR supersedes it, and the old one gets `Status: Superseded by [NNNN](...)`.
- `docs/decisions/README.md` lists every ADR. `src/check_decisions.py` runs in CI (`src/testes.sh`) and fails on a missing field, a numbering gap or duplicate, a broken superseding link, or an ADR missing from the index.
