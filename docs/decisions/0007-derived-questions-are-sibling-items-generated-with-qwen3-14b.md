# 0007. Derived questions are sibling items generated with qwen3:14b and checked by a verifier

- Status: Accepted
- Date: 2026-11-11

## Context

Open question/answer pairs read as incomplete and stage-written recall questions read as a questionnaire, not the ENEM; local generation took about six minutes per base question. Migrated from `docs/decisoes.md` on 2026-11-16, when decisions moved to ADRs ([0011](0011-record-decisions-as-adrs.md)). Earlier wording is in the git history of the Logbook's `CONTEXT.md` and of `docs/decisoes.md`.

## Decision

- Derived questions are multiple choice "sibling items": each keeps the base question's original ENEM support text and gets a new ENEM-style command aimed at another reading skill, with five alternatives and a key placed by the code.
- For the dataset, items are generated offline with `qwen3:14b` (in the app's model catalog) through OpenRouter. `qwen3:4b` was kept for comparison on 65 bases.
- Each item is checked by an external verifier, `deepseek/deepseek-v4.1-flash-1017`, which judges every alternative; only items whose single correct alternative is the key go to labeling. Verifier verdicts are auxiliary signals and are not shown to annotators.
- The run and its numbers are frozen in `data/evals/derived/2026-11-11-irmas/`.
