# Feature Contract — Machine Learning Track (SR1 revision)

Source: [`docs/Logbook_Revisao_SR1.pdf`](../Logbook_Revisao_SR1.pdf), sections 1–8. Section 9 (Ubiquitous Interfaces/design track) is out of scope for this contract.

The ML track has two fronts. Both run locally through Ollama and every reported result says whether it comes from real or synthetic data.

## Front A — ENEM-derived questions

- **Dataset:** ENEM editions 2009–2017 and 2022–2025 merged from `maritaca-ai/enem`, `rlimazzz/enem-2025-*-multimodal` and `eduagarcia/enem_challenge` (Hugging Face); only the 1,662 text-only questions are used. Each question keeps its ENEM edition (year) and area ([ADR 0006](../decisions/0006-enem-dataset-merged-from-2009-to-2025-2024-stays-the-test.md)). The SR1 proposal used 393 questions from 2022–2024.
- **Retrieval submodel:** ENEM questions are embedded with the app's local embedding model and retrieved by similarity to the content being studied.
- **Generation:** each base question produces exactly three derived questions. They are ENEM-style multiple choice "sibling items": the base question's support text, a new command and five alternatives A–E with one key ([ADR 0004](../decisions/0004-derived-questions-are-multiple-choice.md)). The dataset is generated offline with `qwen3:14b` through OpenRouter and checked by the `deepseek/deepseek-v4.1-flash-1017` verifier; `qwen3:4b` is kept for comparison ([ADR 0007](../decisions/0007-derived-questions-are-sibling-items-generated-with-qwen3-14b.md)). In the app, the student's chat model generates them locally.
- **Target variable:** `questao_valida` (binary, human label) is 1 only when the answer does not contradict the base question's answer key, the question covers the same content, it is answerable without seeing the base question, and it has a single correct answer.
- **Data split:** development is 2009–2017, 2022, 2023 and 2025; the test set is 2024, the single held-out edition, evaluated exactly once after model selection. Cross-validation is 5-fold grouped by base question on the development editions only, and the chosen model also gets a leave-one-group-out estimate. No shuffling across editions.
- **Classifier:** binary classification over 8 features derived from the submodel's embeddings (for example similarity to the stem and to the correct alternative) plus 34 lexical features of the question text (command form, alternative lengths and overlap, support of the answer in the base text, area), and optionally 11 `juiz_*` features from a local LLM judge paired with the generator ([ADR 0029](../decisions/0029-the-filter-reads-a-local-llm-judge-paired-with-the-generator.md)). Six families are compared: Logistic Regression, KNN, Decision Tree, Random Forest, **LightGBM** and **XGBoost**, against two baselines (majority class and the similarity rule) and an area-and-batch prior that only knows each (area, batch) invalid rate ([ADR 0017](../decisions/0017-the-classifier-compares-six-families-against-an-area-and-batch-prior.md)). The family and the threshold are chosen on the development editions only; the 2024 test set is read to report, never to decide.
- **Use in the app (Best-of-N):** for each base question the app generates N = 3 candidates, the classifier scores them, and the app serves the one with the lowest P(invalid), only if it is below the model's threshold; otherwise it serves the original ENEM question. The served question feeds the quiz (decoupled from flashcards) and becomes a flashcard reviewed with FSRS. Without the ENEM model the app serves a generated candidate unfiltered ([ADR 0016](../decisions/0016-the-app-serves-the-best-of-n-candidates-with-a-fallback-to-the-original-question.md)).
- **Student performance:** FSRS retrievability is the learner signal; quiz accuracy per ENEM area complements it. There is no simulator.

## Front B — Socratic model

- **Dataset:** bilingual (Portuguese and English) Socratic conversations generated from non-2024 ENEM questions in two formats matching the app — note chat and general-chat retrieval (8 chunks) — replacing the original English SocraticChat (`facat/Socratic`) plan ([ADR 0030](../decisions/0030-the-socratic-model-trains-on-portuguese-conversations-generated-from-enem-questions.md), [ADR 0031](../decisions/0031-the-socratic-model-answers-in-the-language-the-student-writes.md)).
- `Qwen3-1.7B` is fine-tuned with QLoRA and compared with the same base model using the current Socratic instruction, on 60 real scenarios built from 2024 ENEM questions.
- Socratic mode uses the fine-tuned model once the user downloads it. Without it, Socratic mode keeps working with the selected chat model and the current Socratic instruction (plan B, [ADR 0030 in the Logbook](https://github.com/Logbook-Team/Logbook/blob/main/docs/decisions/0030-socratic-mode-falls-back-to-the-current-instruction-without-the-model.md)). The current instruction is also the "without" condition of the RF10 evaluation (`src/socratic/avaliacao.py`).

## Delivery in the app — downloadable predictive models

The app ships no ML dataset and never downloads one. Each front reaches the app as one predictive model that the user downloads from Settings → AI and Chat → Predictive models, marked with the ML badge. Nothing from a front shows in the app until its model is installed.

- **ENEM model:** one file (`enem-model.json.gz`) in a public Hugging Face model repository, pinned by repository, tag and SHA-256 (checked after the download), holding the `questao_valida` classifier and the ENEM questions its retrieval needs. The download runs as a background operation that the user can stop; its progress survives leaving the Settings section. Installing it imports and embeds the bundled questions into the workspace. Removing it hides ENEM again.
- **Socratic model:** the fine-tuned Ollama model, pulled like the chat models. Until it is installed, Socratic mode uses the selected chat model with the current instruction.
- A model that has not been published yet is listed as "Not published yet" with its download disabled.
- Each model has an evaluation run with and without it (`enem-eval.json` from the training in `src/enem/treino.py`; `socratic-eval.json` from `src/socratic/avaliacao.py`), reported as real or synthetic.

## Metrics and acceptance criteria

| Component | Metric | Criterion |
| --- | --- | --- |
| RAG | Hit@8 and MRR over 40 submodel queries and 20 chat questions, each generated from the item that answers it (automatic) | Hit@8 ≥ 0.80, MRR ≥ 0.50 |
| RAG | Faithfulness of chat answers to retrieved chunks (human judged) | ≥ 0.80 of 20 answers |
| RAG | Citation precision (human judged) | ≥ 0.80 |
| RAG | Answer relevance 1–5, two raters | mean ≥ 4 |
| Generation | Valid derived-question rate per model | compared between models |
| Generation | Valid format (command, five alternatives A–E, one key) | ≥ 95% of generations |
| Generation | Diversity: triples without near-duplicates | ≥ 90% of triples |
| Labelling | Cohen's kappa between raters | κ ≥ 0.60 |
| Classifier | F1 of the invalid class (primary) | beats both baselines and the area-and-batch prior in development CV; reported on 2024 test |
| Classifier | Precision, recall, PR-AUC, ROC-AUC with bootstrap CI, Brier score | invalid-class recall ≥ 0.80 |
| Classifier | ROC-AUC over the area-and-batch prior (CV), per batch | ≥ +0.03, else the report flags `noSignalBeyondPrior` |
| Filter | Valid rate among served questions with vs without the model, Best-of-N valid rate and fallback rate, per area and per batch | gain with 95% CI above zero |
| Student | FSRS log loss in temporal order | lower than a constant prediction |
| Student | Retention, mean retrievability, quiz accuracy per area | descriptive |
| Socratic | Valid Socratic turn rate: asks a question, does not reveal the answer, in the student's language (primary) | above baseline, McNemar p < 0.05 |
| Socratic | Answer leakage and language adherence | not worse than baseline |
| Socratic | Blind pedagogical score 1–5 from two people, over the frozen with/without run (promotion criterion, [ADR 0030](../decisions/0030-the-socratic-model-trains-on-portuguese-conversations-generated-from-enem-questions.md)) | model mean ≥ 3.5 and each rater scores it above the answer without the model |
| Local execution | Time to generate three derived questions / tutor reply on minimum hardware | ≤ 30 s / ≤ 10 s (initial targets) |

LLM-as-judge is not used for RAG metrics. Faithfulness, citation precision and answer relevance are judged by two humans and stay pending until their sheets are filled in.

Hit@8 and MRR need no judge: a local model writes each query from one corpus item (10 ENEM questions per area, 20 note chunks), and that item is the relevant one ([ADR 0063 in the Logbook](https://github.com/Logbook-Team/Logbook/blob/main/docs/decisions/0063-rag-retrieval-is-measured-with-queries-derived-from-their-source.md)). The queries are synthetic and the result is a proxy for how students ask: wording close to the source can raise it, and counting only the source as relevant can lower it. While there is no notes corpus for the chat, the ENEM retriever is measured alone and the chat stays pending.

## Functional requirements

| ID | Requirement | Priority | Acceptance |
| --- | --- | --- | --- |
| RF01 | Import ENEM questions and retrieve them through the submodel | MUST | 1,662 text-only questions with area; Hit@8 ≥ 0.80 |
| RF02 | Generate three derived questions per base question with the local LLM | MUST | format and diversity within targets |
| RF03 | Label derived questions by the Front A criteria | MUST | two human raters, κ ≥ 0.60 |
| RF04 | Compare baselines, Logistic Regression, KNN, Decision Tree, Random Forest, LightGBM, XGBoost | MUST | beats baselines and the area-and-batch prior in development CV; 2024 test only reported |
| RF05 | Feed the quiz with multiple-choice derived questions, decoupled from flashcards | MUST | quiz works with ENEM questions |
| RF06 | Serve the best of N candidates and fall back to the original ENEM question when none passes | MUST (cut) | Best-of-N before quiz and flashcards; never serve a rejected candidate |
| RF07 | Turn approved questions into FSRS-reviewed flashcards | MUST | review history per area |
| RF08 | Evaluate RAG with the metrics above | MUST | retrieval report (automatic); faithfulness, citation and relevance report (two humans) |
| RF09 | Generate bilingual Socratic training dialogues and fine-tune the Socratic model | MUST | blind score from two people passed; model in Ollama |
| RF10 | Evaluate the Socratic model against the current instruction | MUST | report over 60 scenarios |
| RF11 | Use the fine-tuned model in Socratic mode | MUST (cut) | Socratic mode uses the downloaded model when installed and falls back to the current instruction without it |
| RF12 | Show retention, retrievability, and quiz accuracy per area | SHOULD | indicators over real use |

**Cut order:** if time runs short, RF12 is dropped and RF06/RF11 become SHOULD. If Front B stops at the week-10 checkpoint, RF09/RF11 become SHOULD and RF10 evaluates only the current instruction.

**Non-functional:** local execution through Ollama, reproducibility, leakage-free splits, and a real-vs-synthetic marker on every result.

**Course requirements (2026-11-11):** the course's official ML project specification adds to this contract an EDA notebook over the bootstrap dataset, an Apache Airflow pipeline, an inference API, a dashboard that reads the API with runtime monitoring, and one Docker Compose that starts everything. Where it differs from the SR1 proposal, the course specification wins; the requirements and the gap analysis are in [`../requisitos.md`](../requisitos.md) and the decision in [ADR 0005](../decisions/0005-course-specification-for-the-ml-project.md).

**Out of scope:** the student simulator, mastery estimation, Smart Review with a custom model, automatic quiz adaptation, and MQTT. There is no embedded system to publish to a broker and the app speaks HTTP, so new data reaches the pipeline through the inference API (decision of 2026-11-11).

**Demo plan B:** `qwen3:1.7b` as the minimum model plus 20 base questions with pre-generated derived questions and answers (generated offline by `qwen/qwen3-14b`, because the minimum model did not pass the generator's checks; [ADR 0020](../decisions/0020-the-demo-plan-b-pack-is-generated-offline-by-qwen3-14b.md)). The Logbook's `cmd/logbook-ml bench` records the local-execution timings together with the machine specs, and `src/geracao/geracao.py planb` here writes the pack as Markdown notes for the app's folder import, so the demo runs without live generation ([`../README.md`](../README.md), [`../sr2-rehearsal.md`](../sr2-rehearsal.md)).
