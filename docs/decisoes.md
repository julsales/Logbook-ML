# Decisões da trilha de ML

As decisões duráveis sobre a trilha de ML, trazidas do `CONTEXT.md` do Logbook quando a trilha mudou para este repositório (2026-11-16). As decisões novas da trilha entram aqui; as do app continuam no `CONTEXT.md` do Logbook. Os caminhos citados nas entradas antigas (`ml/...`) agora são `...` na raiz deste repositório; `internal/ml/...` continua no Logbook.

### Este repositório guarda só o treino; o app roda os modelos — 2026-11-16

- Julia conversou com o professor e decidiu separar a trilha de ML do Logbook. O treino precisa ser reproduzível com Docker e ficar separado do app.
- Os dois repositórios ficam na organização Logbook-Team: `Logbook` (o app) e `Logbook-ML` (este).
- Aqui fica **só o treino**: os dados, o treino do classificador em Python (scikit-learn, `src/enem/`), o do modelo socrático (`src/socratic/`), o MLflow, o dashboard, o Docker Compose e a documentação da disciplina. O treino não depende do código do Logbook.
- **O Logbook implementa os modelos.** Todo o código que o app roda fica lá em Go (`internal/ml/`): a inferência do classificador (regressão logística, KNN, árvore ou random forest, lida do JSON que o treino exporta), o empacotamento do modelo ENEM para download (`enem-model-pack`), o download, a geração de questões, os atributos do classificador e o modo socrático. O Logbook testa que a inferência em Go dá o mesmo resultado que o scikit-learn (arquivo gerado por `src/enem/paridade.py`).
- **A avaliação do app fica no Logbook.** A linha de comando `cmd/logbook-ml` do Logbook gera questões e planilhas de rotulagem, calcula os atributos (`data/features.jsonl`) e avalia o RAG, o chat e o modo socrático. Ela grava os resultados em `data/` daqui (JSON e CSV), e este repositório só os importa para o treino, o MLflow, o dashboard e o relatório (Julia aprovou, 2026-11-16).
- ~~O código de ML que o app usa é um módulo Go neste repositório, importado pelo app, com o Logbook como submódulo para a linha de comando~~ (substituído no mesmo dia pela divisão acima).

### ENEM dataset merged from 2009 to 2025; 2024 stays the test — 2026-11-11

- Julia decided to merge more ENEM editions and keep 2024 as the single test edition: development is 2009–2017, 2022, 2023 and 2025; test is 2024. The proposal's split was 2022–2023 for development and 2024 as a later time window. With 2025 in development, 2024 is a held-out edition, not a later window. The merged dataset comes from `maritaca-ai/enem`, `rlimazzz/enem-2025-*-multimodal` and `eduagarcia/enem_challenge`, each record with an explicit area (`ml/training/enem_dataset.py`).

### Derived questions: sibling items, qwen3:14b over OpenRouter, DeepSeek verifier — 2026-11-11

- Derived questions are multiple choice "sibling items": each keeps the base question's original ENEM support text and gets a new ENEM-style command aimed at another reading skill, with five alternatives and a key placed by the code. Julia chose this after open question/answer pairs read as incomplete and stage-written recall questions read as a questionnaire, not the ENEM.
- For the dataset, items are generated offline with `qwen3:14b` (in the app's model catalog) through OpenRouter, because local generation took about six minutes per base question. `qwen3:4b` was kept for comparison on 65 bases. Each item is checked by an external verifier, `deepseek/deepseek-v4.1-flash-1017`, which judges every alternative; only items whose single correct alternative is the key go to labeling. Verifier verdicts are auxiliary signals and are not shown to annotators. The run and its numbers are frozen in `ml/experiments/evals/derived/2026-11-11-irmas/`.

### RAG evaluation — 2026-10-25

- RF08 evaluates ENEM and general-chat retrieval separately with 40 and 20 human-reviewed relevance queries. Hit@8 uses the first eight eligible results; MRR uses the full eligible production ranking, without the UI result cap.
- Faithfulness, citation support, and answer relevance require two distinct human raters; no LLM judge or fabricated annotations. Query candidates are explicitly synthetic and unreviewed until the team supplies relevance judgments.
- General chat currently exposes turn-level source references. Citation evaluation requires human alignment to verbatim answer sentences; unaligned references are unsupported. Reports name this protocol instead of claiming the app emits inline citations.
- RF08 chunk identities distinguish source files and repeated occurrences, remaining stable when the same source-file inventory is rebuilt with different SQLite ids. Positive reference-support judgments require both a verbatim answer claim and an excerpt of its captured source; this measures support under human alignment, not model-emitted inline citation accuracy.
- Experiment evidence stays in the ignored ML workspace. Aggregate reports omit note bodies, prompts, and generated answers and distinguish real/synthetic/mixed provenance.

### Machine Learning track scope (SR1 revision) — 2026-10-20

- The revised proposal `ml/docs/Logbook_Revisao_SR1.pdf` defines the ML scope; its contract lives in `docs/specs/ml-track.md`.
- Front A: ENEM questions (`maritaca-ai/enem`, 393 without images) are retrieved by the embedding submodel; a local LLM generates three derived questions per base question; a binary classifier over human `questao_valida` labels filters them before the quiz and flashcards.
- Front B: a Qwen3-1.7B model fine-tuned with QLoRA on role-inverted SocraticChat drives Socratic mode. ~~Falling back to the current instruction when the model is missing~~ (superseded 2026-11-10: Socratic mode exists only once the Socratic model is downloaded, see below).
- The student simulator, mastery estimation, Smart Review custom model, and automatic quiz adaptation are out of scope. FSRS is the learner-performance signal. ~~Bootstrap dataset, Airflow, MQTT, local API, and technical dashboard are out of scope~~ (superseded 2026-11-11, see below).
- Everything about the ML track that is not app code lives in `ml/` (decision of 2026-11-10, replacing the separate `logbook-ml` repository): the `logbook-ml` CLI (`ml/src/logbook-ml`), docs and the SR1 proposal PDF (`ml/docs/`), training (`ml/src/`), MLflow tracking and Model Registry (`ml/src/mlflow/`, `ml/notebooks/`), the metrics dashboard (`ml/app/`) and data and results (`ml/data/`). Rule: Go everywhere, Python only where Go cannot do it (QLoRA training, MLflow, Streamlit). `internal/ml/` stays at the root because the app imports it. The ML dashboard and MLflow are offline tools for reporting the ML-track results to the course; they are not part of the app, so the "technical dashboard" exclusion above (an in-app dashboard) still holds.
- Every reported ML result states whether it comes from real or synthetic data; 2024 ENEM is the single held-out test window.
### Course specification for the ML project — 2026-11-11

- The course published its official ML project specification; it sets what is graded and is summarised, with the gap analysis, in `ml/docs/requisitos.md`. Where it differs from the group's proposal, the course specification wins.
- In scope from now on: an EDA notebook over the bootstrap dataset (ENEM questions plus the labelled derived questions), at least five interpreted visualisations, holdout + k-fold + Leave-One-Out when applicable, documented hyperparameter search, a baseline plus at least three of KNN, Decision Tree, Random Forest, AdaBoost and MLP, separate MLflow experiments, Apache Airflow, an inference API, one Docker Compose that starts everything, a dashboard that reads the API, and the report in the SBC template.
- Derived questions are ENEM format, multiple choice A–E with one key (Julia, 2026-11-11), replacing the question-and-answer pairs of the SR1 proposal. This is a deliberate departure from the proposal; the generation method is still a prototype, and the classifier features will change with it.
- No embedded system and no MQTT (Julia, 2026-11-11): nothing would publish to a broker, and the app speaks HTTP. New data reaches the pipeline through the inference API and is stored in a database. The report justifies this.
- `ml/` follows the course's suggested repository layout (Julia, 2026-11-11): `ml/data/` (was `ml/experiments/`), `ml/notebooks/`, `ml/src/` (training code: `logbook-ml/` CLI, was `ml/cmd/logbook-ml`; `enem/` and `socratic/`, were `ml/training/`; `mlflow/`, was `ml/mlflow/`), `ml/dags/`, `ml/api/`, `ml/app/` (dashboard, was `ml/dashboard/`), `ml/mlruns/` (MLflow store, was `ml/experiments/mlflow/`), `ml/reports/`, `ml/requirements.txt`. Older entries above that name the previous paths are superseded on paths only.

### ML features are downloadable predictive models — 2026-11-10

- The ML track's contribution in the app is **two auxiliary predictive models the user downloads**: the **ENEM model** (questao_valida classifier, RF04/RF06) and the **Socratic model** (Qwen3-1.7B fine-tuned with QLoRA, RF09–RF11). Both are listed in Settings → AI and Chat → "Predictive models", next to the chat models, with the download icon and an "ML" badge.
- The app ships **no dataset** and never downloads a dataset. The ENEM model is one file (`enem-model.json.gz`) holding the classifier and the text-only ENEM questions it checks against; downloading it is what turns on the ENEM features (quiz section, flashcard action, ENEM progress in reviews). Removing it hides them again.
- Downloading the Socratic model is what turns on Socratic mode: without it the Socratic button is disabled and explains where to download it; with it, Socratic turns in note chat and general chat always use the Socratic model (Ask and Explain keep the selected chat model). It is pulled through Ollama from `hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M`.
- Each predictive model has an evaluation with and without it: `logbook-ml enem-eval` for the ENEM model; `logbook-ml socratic-eval` compares the Socratic model with the base model under the same current Socratic instruction (RF10).
- Both models are published on **Hugging Face** (decided 2026-11-10), because the app downloads without signing in and this repository is private: the ENEM model as `enem-model.json.gz` in the public model repository `julsales/logbook-enem-model` at a tag, the Socratic model as the GGUF that Ollama pulls from `hf.co/julsales/logbook-socratic-qwen3-1.7b`. A build pins each published version (ENEM: repository, tag and SHA-256, checked after the download); until a trained model is published, its download shows "Not published yet".
- In code, ML-track production Go packages live under `internal/ml/` (`enem`, `enemmodel`, `enemstudy`, `derived`, `labeling`, `validity`, `rageval`, `studystats`), their Wails methods and wiring live in `app_ml.go`, and their frontend lives in `frontend/src/ml/`. Core packages never import `internal/ml/`; only the app wiring does. `internal/rag` stays core because note chat uses it. The offline experiments stay in `ml/src/logbook-ml`.

### Derived questions are multiple choice — 2026-11-10

- Julia decided that derived questions carry five alternatives A–E with one correct letter and plausible distractors, ENEM style, instead of the open question/answer pairs the SR1 proposal describes ("pergunta e resposta"). She judged the open pairs incomplete after reviewing a 10-question trial. The correct alternative's text stays the answer, so `questao_valida` features, the quiz and flashcards keep working on question + answer; `resposta_unica` now means exactly one alternative is correct and it is the marked one.
