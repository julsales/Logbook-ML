# 0004. Derived questions are multiple choice

- Status: Accepted
- Date: 2026-11-10

## Context

Julia judged the open pairs incomplete after reviewing a 10-question trial. Migrated from `docs/decisoes.md` on 2026-11-16, when decisions moved to ADRs ([0011](0011-record-decisions-as-adrs.md)). Earlier wording is in the git history of the Logbook's `CONTEXT.md` and of `docs/decisoes.md`.

## Decision

- Derived questions carry five alternatives A–E with one correct letter and plausible distractors, ENEM style, instead of the open question/answer pairs the SR1 proposal describes ("pergunta e resposta").
- The correct alternative's text stays the answer, so `questao_valida` features, the quiz and flashcards keep working on question + answer; `resposta_unica` now means exactly one alternative is correct and it is the marked one.
