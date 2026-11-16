# 0001. Machine Learning track scope (SR1 revision)

- Status: Accepted
- Date: 2026-10-20

## Context

Migrated from `docs/decisoes.md` on 2026-11-16, when decisions moved to ADRs ([0011](0011-record-decisions-as-adrs.md)). Earlier wording is in the git history of the Logbook's `CONTEXT.md` and of `docs/decisoes.md`.

## Decision

- The revised proposal [`Logbook_Revisao_SR1.pdf`](../Logbook_Revisao_SR1.pdf) defines the ML scope; its contract is [`docs/specs/ml-track.md`](../specs/ml-track.md).
- Front A: ENEM questions are retrieved by the embedding submodel; a local LLM generates derived questions per base question; a binary classifier over human `questao_valida` labels filters them before the quiz and flashcards.
- Front B: a Qwen3-1.7B model fine-tuned with QLoRA on role-inverted SocraticChat drives Socratic mode once the Socratic model is downloaded ([0003](0003-the-models-are-downloadable-predictive-models.md)); without it, Socratic mode falls back to the current instruction ([ADR 0030 in the Logbook](https://github.com/Logbook-Team/Logbook/blob/main/docs/decisions/0030-socratic-mode-falls-back-to-the-current-instruction-without-the-model.md)).
- The student simulator, mastery estimation, a custom Smart Review model and automatic quiz adaptation are out of scope. FSRS is the learner-performance signal. ~~Bootstrap dataset, Airflow, MQTT, local API and technical dashboard are out of scope~~: superseded by the course specification ([0005](0005-course-specification-for-the-ml-project.md)).
- Every reported ML result states whether it comes from real or synthetic data; 2024 ENEM is the single held-out test window.
