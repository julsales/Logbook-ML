# ML track — how to run

Overview of this repository (training, MLflow and dashboard): [`README.md`](../README.md). Every `data/...` path below is this repository's data folder.

Requirements from the group and from the course, with the decisions on where they differ and the gap analysis: [`requisitos.md`](requisitos.md).

Decisions about training, data and evaluation, one per file: [`decisions/`](decisions/README.md). Kinds of docs here: this file is the how-to guide; [`specs/ml-track.md`](specs/ml-track.md) and [`requisitos.md`](requisitos.md) are reference; [`decisions/`](decisions/README.md) explains why; [`plan.md`](plan.md) is the plan and [`memory.md`](memory.md) lists the working conventions.

RF08 retrieval and answer evaluation evaluates the app itself, so it lives in the Logbook (`docs/rag/README.md` and `specs/technical/rag-evaluation.md` there); its reports land in `data/` here. Retrieval (Hit@8 and MRR) is automatic: `rag-queries` writes each query from the item that answers it, `rag-eval -retrieval-only` measures it, and `python3 src/rag/relatorio.py --run <run.json>` writes `data/rag-report.json` with the human judgment marked as pending. `-enem-only` measures the ENEM retriever while there is no notes folder for the chat. The step that scores the two humans' answer sheets (`rag-score`, now `src/rag/pontuar.py`) only reads result files, so it lives here: `python3 src/rag/pontuar.py --run <run.json> --a <sheet-a> --b <sheet-b>` writes `data/rag-report.json`, byte for byte what the Go command wrote (it never overwrites: rename a retrieval-only report first). Tests: `cd src/rag && python3 -m unittest`.

Operational guide for the offline steps of the ML track. This repository holds the data and the training (Python). Everything that runs the app's code is in the Logbook, in Go: `internal/ml/` (ENEM base, derived questions, labeling, classifier features and inference, the ENEM model bundle, Socratic mode, RAG evaluation) and the command line `cmd/logbook-ml`. The contract (targets, splits, metrics) is [`docs/specs/ml-track.md`](specs/ml-track.md); the source proposal is [`docs/Logbook_Revisao_SR1.pdf`](Logbook_Revisao_SR1.pdf).

Steps marked **(Logbook)** run from the root of a Logbook clone with `go run ./cmd/logbook-ml <command>` (no arguments lists the commands); they reuse the app's packages and the local Ollama runtime and read and write this repository's `data/` (`LOGBOOK_ML_DATA`, default `../Logbook-ML/data`). Experiments use their own workspace (`data/workspace.sqlite3`, ignored by git), never the student's real workspace. Training steps run here.

## RF01 — ENEM questions and the retrieval submodel

```bash
# 1. Download maritaca-ai/enem (needs internet access to huggingface.co)
python3 src/enem/enem_dataset.py --out data/enem

# 2. (Logbook) Import the text-only questions and embed them with the app's embedding model (needs Ollama running)
go run ./cmd/logbook-ml enem-import -dir ../Logbook-ML/data/enem
```

`src/enem/enem_dataset.py` merges three Hugging Face datasets into one file per edition, with an explicit `area` on every record: `maritaca-ai/enem` (2022–2024, preferred where editions overlap), `rlimazzz/enem-2025-d1/d2-multimodal` (2025) and `eduagarcia/enem_challenge` (2009–2017; its second 2016 application is kept as `aplicacao2_questao_NN`). Areas of the older editions come from the question number in each edition's block order (2009: Natureza, Humanas, Linguagens, Matemática; 2010–2016: Humanas, Natureza, Linguagens, Matemática; from 2017: Linguagens, Humanas, Natureza, Matemática), checked by embedding each block against the 2022–2025 areas. `MANIFEST.json` lists counts per edition, source and area: 1,662 text-only questions (humanas 535, linguagens 464, natureza 361, matemática 302). The merged files are versioned in `data/enem/`, so runs do not depend on the sources staying online; rerun the script only to refresh them. `enem-import` prints the stored count per edition and area. Records marked `IU` (image understanding), with figures or image placeholders, are skipped. The `ledor` flag only says the question also appears in the screen-reader edition, so those records are kept. Area comes from an explicit `area` field when present, otherwise from the standard ENEM question numbering. Retrieval searches only the development editions (2009–2017, 2022, 2023, 2025) by default; pass `-years 2024` (or another list) to search the test edition explicitly, and `-area natureza` to restrict the area.

## RF08 — reproducing the RAG retrieval run

The three study notes used as the chat corpus and the 40 + 20 queries of the 2026-12-08 run are versioned in `reports/relatorio-sbc/` (`rag-corpus/` and `consultas-rag/`), so anyone can index the notes with `rag-index -dir`, run `rag-eval -retrieval-only` and compare the result. Keep the folder name `rag-corpus`: it is part of each chunk's identity. Steps and expected numbers: [`reports/relatorio-sbc/consultas-rag/README.md`](../reports/relatorio-sbc/consultas-rag/README.md).

## RF05 + RF07 — ENEM questions in the app

No CLI step. The app ships without any ENEM data. ENEM features appear only after the user downloads the **ENEM model** in Settings → AI and Chat → "Predictive models": one file with the questao_valida classifier (RF04/RF06) and the text-only ENEM questions it checks against, built with `enem-model-pack` below. Downloading verifies the published SHA-256, then stores the questions in the workspace and embeds them in a background job (a workspace opened later gets them on its first generation). In a note's Quiz tab, "Generate from ENEM questions" derives questions with the selected chat model; "Questões do ENEM" starts a quiz from them. The Flashcards tab turns chosen pairs into FSRS cards after confirmation. Every ENEM surface carries an "ML" badge. Derived rows live in `enem_derived_questions` (migration 008) with the RF06 verdict columns `p_invalid`, `filter_decision`, `filter_model`; `internal/ml/enemstudy.Filter` (Logbook) is the consumer side of the RF06 contract, implemented by `validity.Filter`.

## RF12 — Student indicators

No CLI step. With the ENEM model downloaded, the Study view (sidebar → Study) shows retention, mean FSRS retrievability and ENEM quiz accuracy per area, and the FSRS log loss versus a constant prediction over the real review log, whenever there are no cards due or a session ends. `internal/ml/studystats` (Logbook) computes it from `review_logs`, `review_items`, `flashcards.enem_area` and `quiz_questions.enem_area`.

## RF02 — Derived questions

### Generating the training dataset here (Python)

The batch generation of the dataset lives in this repository ([ADR 0013](decisions/0013-dataset-generation-lives-here-prompts-are-sourced-here.md)): `src/geracao/`, Python standard library only, no Logbook, Go or Ollama needed. It follows the stages and checks described below, with the same prompts as the Logbook's generator, and **this repository is the source of the prompts**: improve and test them here, then carry a version that worked into the Logbook by a pull request there.

```bash
# The key goes in .env (git ignores it): OPENROUTER_API_KEY=... (OPENROUTER_KEY also works)

# 1. Draw the base questions from data/enem/ (default: 100 dev from 2009–2017, 2022, 2023, 2025 and 48 test from 2024, stratified by area)
python3 src/geracao/geracao.py amostra

# 2. Generate three A–E items per base question with qwen/qwen3-14b (resumable; Ctrl-C keeps progress)
python3 src/geracao/geracao.py gerar --workers 4

# 3. Re-judge every item with deepseek/deepseek-v4.1-flash-1017 (resumable)
python3 src/geracao/geracao.py verificar --workers 4

# 4. Kept and discarded items per area, and the discard reasons
python3 src/geracao/geracao.py relatorio
```

To draw a labeling batch balanced by area, give quotas instead of totals: `amostra --dev-por-area humanas=330,linguagens=170 --teste-por-area humanas=0,linguagens=0`. After `verificar`, `selecionar --por-area 100` keeps up to 100 approved items per area (drawn with `--semente`) from `derived-verified.jsonl` into `derived-selected.jsonl`, which `rotulagem.py exportar` reads. Humanas and linguagens approve far fewer items than matematica and natureza (about 0.3 and 0.4 items per base question, against 1.8 for matematica in the same run), so draw more base questions for them.

Files go to `data/geracao/` (`base-questions.jsonl`, `derived.jsonl`, `derived-verified.jsonl`), in the same JSON format as the Logbook's generator: one generation per line with `baseId`, `split`, `area`, `model`, `pairs`, `rejected` (with `reason`), `formatValid`, `diverse` and `synthetic`. Every flag has a default; `--help` lists them. Use `--limit 2` for a cheap trial. `--similarity` (default 0.93) uses `nomic-embed-text` in a local Ollama when one is running and is skipped otherwise. The sample comes from Python's random generator, so it is not the same draw as `derive-sample` for the same seed. Tests: `cd src/geracao && python3 -m unittest`.

### Generating with the app's Go code (older batches)

The Logbook's `derive-generate`, `derive-verify`, `derive-sample` and `derive-report` were removed from the Logbook (its ADR 0032, and [ADR 0014](decisions/0014-labeling-and-sampling-commands-live-here.md) here). The earlier batches such as `lote-14b` came from them, and the stages below describe what both generators do. `derive-sample` is now `amostra`, and `derive-report` is now `relatorio`, whose second table gives format (target ≥95%), diversity (≥90%) and latency (median ≤30 s) per model and split.

Derived questions are multiple choice, ENEM style: a self-contained question, five alternatives A–E with plausible distractors, and the letter of the one correct alternative. This is a deliberate decision by Julia on 2026-11-10, after reviewing a trial of open question/answer pairs: the proposal (`docs/Logbook_Revisao_SR1.pdf`, Section 3) says each derived question has "pergunta e resposta", and the open pairs read as incomplete next to ENEM items. The answer is still recorded as the correct alternative's text, so features, the quiz and flashcards keep reading a question and its answer.

`derive-generate` writes them in stages (Logbook `internal/ml/derived/staged.go`), with Ollama's JSON-schema output and the model's reasoning on in every stage (turning it off made items much worse in the 10-question trial):

1. The model reads the base question and writes three sibling items on the **same original support text** (the ENEM passage, poem, report or problem situation, split from the command by `derived.SplitStem`): each has a new ENEM-style command aimed at a different reading skill (author's intent, linguistic or argumentative resource, function of a passage, inference, historical or social context, or another quantity in the same problem), the correct answer, the passage that justifies it, and a one-line justification. The support text is never rewritten, so no invented quotes or facts reach the item, and every item carries it as `context`. Any arithmetic goes in an `expressao` field that `derived.Eval` computes (numbers, `+ - * /` and parentheses only; nothing the model writes is executed).
2. The model writes four distractors per question; for computed answers the code builds them from typical calculation errors instead (`derived.NumericDistractors`: forgotten factor, inverted operation, unit slip, order of magnitude), with the same unit.
3. The code shuffles the five alternatives (reproducibly, seeded by model, base id and index) and records the key, so the key is correct by construction.
4. Checks: the cited passage must exist in the support text (`derived.QuoteIn`, except for computed answers), all alternatives share one style (`derived.StyleAlternative`, so the key cannot stand out), no empty or repeated alternative, none copied from the exam or reused from another derived question (one retry of step 2), no distractor at or above cosine 0.93 to the key with `nomic-embed-text` (`-similarity`), and a blind self-check where the model solves the item, with its support text, and must pick the key and say only one alternative is correct.

Offline, the generator can run through OpenRouter instead of local Ollama: `derive-generate -api qwen/qwen3-14b -models qwen3:14b -workers 16` (the key is `OPENROUTER_API_KEY` in the environment or in `.env`, which git ignores). `qwen3:14b` is in the app's model catalog, so its items still represent what the app generates. Then `derive-verify` re-judges every item with an external verifier (default `deepseek/deepseek-v4.1-flash-1017`), which sees the support text, the command and the alternatives and judges each alternative; an item passes only when exactly one alternative is correct and it is the key. Items the generator's self-check discarded are judged again, because the self-check rejects many good items; structural discards stay. Run `rotulagem.py exportar` on the verified file.

Kept items go to `pairs`; discarded ones go to `rejected` with the reason. Each item carries `signals` (computed, expression, max similarity, self-check pick) for EDA; only the embedding similarity is cheap enough to become a classifier feature. `-workers 2` (the default) runs two base questions in parallel; more parallel contexts can fill a 16 GB GPU.

The base question travels to the model as the delimited note document, never inside the instructions. A reply counts as valid format only when it holds exactly three items, each with a non-empty question, five non-empty alternatives that do not repeat each other (after case, accent and punctuation folding), and one correct letter A–E (reasoning blocks, code fences and letter labels on the alternatives are tolerated). A triple is diverse when no two of its questions, and no two of its correct answers, reach word-set Jaccard 0.8 after case and accent folding. The answer check catches triples that only rephrase one question. The instructions ask for questions that carry the context they need, cover different aspects with different answers, vary the position of the correct alternative, and never cite the base question. Every generation is marked synthetic, since its content is LLM-generated.

**Published for the dashboard.** Two results that already existed in the repository are written in the format the dashboard reads, so the Dados tab shows them. `data/derive-report.json` summarizes the 246 generations of `data/evals/enem-real/2026-12-02/generations.jsonl` (`qwen/qwen3-14b` through OpenRouter, 2024 bases): format and diversity only, because API latency says nothing about the local-hardware target. `data/label-agreement.json` is `rotulagem.py concordancia --json` over the 60 pilot items, `data/labeling/lote-py/pilot-a.csv` against the `pilot-b.csv` of pull request #74: the agreement is below the 0.60 target, and the training labels are not two-person labels ([0024](decisions/0024-lote-py-labels-are-the-assistant-pre-labels-accepted-in-bulk-after-review.md)). Neither file is rewritten by the pipeline; write it again when its source changes.

## RF03 — Labelling and agreement

```bash
# 1. Blind sheets (one per annotator; no model, split, or area columns; rows shuffled). Add -pilot 60 for a pilot round:
#    60 items drawn at random with the seed, the same ones in every annotator's pilot sheet.
python3 src/geracao/rotulagem.py exportar --anotadores a,b --piloto 60

# 2. Each annotator fills the four 0/1 criteria in their sheet (sim/não also accepted)
#    consistente_gabarito, mesmo_conteudo, independente, resposta_unica
#    The sheet shows the derived question, its alternatives A–E and the alternative the model marked as correct;
#    resposta_unica = 1 only when exactly one alternative is correct and it is the marked one.
#    Instead of editing the CSV by hand, open tools/rotulagem/index.html in Chrome or Edge (see its README).

# 3. Agreement on questao_valida and per criterion (target κ ≥ 0.60; works on partly filled sheets).
#    Kappa is undefined when chance agreement is 1 (for example, both raters use only one constant label);
#    the report prints null/undefined and does not meet the target in that case.
python3 src/geracao/rotulagem.py concordancia -a data/labeling/sheet-a.csv -b data/labeling/sheet-b.csv

# 4. Final dataset; disagreements go to disagreements.csv to adjudicate, then pass it back
python3 src/geracao/rotulagem.py juntar -a data/labeling/sheet-a.csv -b data/labeling/sheet-b.csv --adjudicacao data/labeling/disagreements.csv
```

Each sheet has the four criteria plus the three extra yes/no columns the AI judge also answers (`concorda_com_comando`: the command is a complete sentence that every alternative completes; `nao_copia_texto`: the alternatives do not copy the base text; `mantem_a_area`: the item still needs the skill of its area) and a 1-3 `qualidade` grade. `questao_valida` is 1 when the four criteria, the three extras are 1 and `qualidade` is 2 or 3 (the judge's full rule). A sheet that only has the four criteria (the ones already handed out) still reads, and then `questao_valida` is 1 only when all four are 1; `concordancia` and `juntar` print a warning saying which rule applied. Sheets already exported keep their old columns: export again to get the new ones (the labeling app also adds them when you open an old sheet). `concordancia` reports the kappa of each extra column and a quadratic-weighted kappa (plus the exact agreement) for `qualidade`, over the items both people answered fully.

Lesson (2026-12-07): the AI judge missed copied answers, cut commands, the area skill and independence that the human raters caught, so it is not a reference for labels; assistant pre-labels (`pre_*` columns) are only suggestions a person confirms ([0023](decisions/0023-assistant-pre-labels-are-suggestions-that-a-human-confirms.md)).

For `lote-py` Julia accepted the reviewed pre-labels in bulk instead (2026-12-08, [0024](decisions/0024-lote-py-labels-are-the-assistant-pre-labels-accepted-in-bulk-after-review.md)): rater A's labels for the 60 pilot items, the pre-labels for the other 306, with the corrections of an independent review and the ENEM scope audit (`data/labeling/lote-py/correcoes-revisao.json`). `python3 src/geracao/rotulos_finais.py` writes `rotulos-finais.csv` and the pipeline batch `data/input-humano/lote-py/`. Scope follows the Matriz de Referência do ENEM ([Inep](https://download.inep.gov.br/download/enem/matriz_referencia.pdf)): an item that needs content outside it (derivatives, continuous averages, memorized laws) fails `mantem_a_area`; asking for historical context is valid (Ciências Humanas H1, H3, H15), inventing a period or event the text does not support is not.

The merged dataset (`data/labelled.jsonl`) also carries the judge's field names, so the pipeline reads a human batch like an AI-judged one: `judgeCriteria`, `judgeCommandAgrees`, `judgeKeepsArea`, `judgeCopiedText` (the inverse of `nao_copia_texto`) and `judgeQuality`, plus `labelRule` (`completa` or `humana`, whichever applied). Where both people agree each criterion is 1 only if both said 1 and the grade is the lower one; an adjudicated item keeps the fields of the person the decision confirms, so the label and the fields never contradict each other. Without the extras only `judgeCriteria` is written. The merged dataset (`data/labelled.jsonl`) keeps split, area, model, and base id for the classifier, and marks every row synthetic because the questions are LLM-generated even though the labels are human.

## RF04 — questao_valida classifier

```bash
# One command: data/input/ -> features (8 embedding read from each batch's cached features.jsonl, Ollama only for
# items without them (optional `embeddings` Compose profile, ADR 0021); 34 lexical) -> grouped 5-fold CV on the
# development editions, one test on 2024 -> report + exported model -> MLflow -> Model Registry
docker compose up --build                      # or: python3 src/pipeline/run.py   (ADR 0018)
# The Logbook CLI (`go run ./cmd/logbook-ml classify-features`) is no longer needed to train; it stays the
# reference for the app-side features: python3 src/enem/embeddings.py verificar data/input/<batch>
```

The positive class is **invalid**, since the app uses the classifier to discard questions. Features (Logbook `internal/ml/validity/features.go`, the same code the app filter runs) are embedding similarities of the derived question to the stem, of the answer to the correct and to the closest wrong alternative (and their margin), of the question+answer pair to stem+key, of the question to its own answer, plus log word counts.

Training is `src/enem/treino.py` (scikit-learn, LightGBM and XGBoost). LightGBM and XGBoost join the families listed next (trees × depth grids), the report adds an area-and-batch prior baseline, and the filter evaluation reports per batch and Best-of-N ([ADR 0016](decisions/0016-the-app-serves-the-best-of-n-candidates-with-a-fallback-to-the-original-question.md), [ADR 0017](decisions/0017-the-classifier-compares-six-families-against-an-area-and-batch-prior.md)). Compared families: two baselines (majority-class prior; a one-feature rule on answer-vs-key similarity) and Logistic Regression (C grid), KNN (k grid), Decision Tree (depth grid) and Random Forest (trees × depth grid). Folds group all derived questions of a base question together; `--folds` must be at least 2 and no greater than the number of distinct development base questions. Each learner family keeps its best configuration by mean fold F1; its decision threshold is the best out-of-fold F1 that keeps invalid recall ≥ 0.80. Baselines keep their fixed label semantics: the prior predicts the training majority class at threshold 0.5, and the similarity rule uses its fitted cut without a second recall-driven threshold adjustment. Each family is then refit on all development data and scored **once** on 2024. The exported model (`data/validity-model.json`, in the JSON shape the app's `validity.Classifier` reads, written by `src/enem/exportar.py`) is the non-baseline family with the best cross-validated F1, never chosen by the test score; it also gets a leave-one-group-out estimate (one base question held out at a time) on the development data. The Logbook checks that its Go inference gives the same P(invalid) as scikit-learn, with a fixture written by `src/enem/paridade.py`. Reported: invalid-class F1 (primary), precision, recall, PR-AUC, Brier, whether each model beats both baselines on 2024, and whether recall ≥ 0.80. The threshold is tuned on the same out-of-fold predictions the CV F1 summarizes, so CV F1 is slightly optimistic; the 2024 score is the unbiased one.

**Training on human-reviewed labels (2026-12-08).** `INPUT_DIR=data/input-humano python3 src/pipeline/run.py` trains on the 363 items of `lote-py` with the labels of [0024](decisions/0024-lote-py-labels-are-the-assistant-pre-labels-accepted-in-bulk-after-review.md) (293 dev, 70 test, 31% invalid). Result: no signal. Grouped-CV ROC-AUC per family: logistic regression 0.50, KNN 0.55, decision tree 0.53, random forest 0.51, LightGBM 0.55, XGBoost 0.55, against 0.50 for the area prior; the selected model (KNN, best CV F1) rejects 81% of the 2024 items and no family beats the baselines. More than half of the invalid items have a wrong or ambiguous key, which no feature measures. `ATRIBUTOS_ERROS=1` adds 11 error-type flags ([0025](decisions/0025-error-type-flags-are-opt-in-and-training-only.md)); they leave the CV between 0.51 and 0.56 and are training-only until the app computes them. A learning curve on 25% to 100% of dev stays flat (0.51 to 0.54), so more items with the same features would not help. `ATRIBUTOS_RESOLVEDOR=1` adds the answers of an LLM that solves each item without the key ([0026](decisions/0026-the-llm-solver-signal-is-a-study-feature.md), MiniMax M4, stored in `resolvedor.jsonl`). It is the first feature with signal: grouped-CV ROC-AUC 0.58, or 0.59 together with the flags, and 0.59 on the 2024 test, against 0.50 for the area prior. That is weak (the selected models still reject 63% to 80% of the items), and runs with the flags or the solver are never put in Staging, because the app computes neither. Next steps are in Linear LOG-69.

**Which feature group matters.** `validity-report.json` also carries `featureGroups`: the chosen family and configuration trained again on only the 8 embedding features, only the 34 lexical ones and all of them, with ROC-AUC in the grouped CV and on the 2024 test, pooled and inside each batch (the pooled model's out-of-fold and test predictions, restricted to the batch, so telling the batches apart does not count as signal). The dashboard shows it in the Treino tab and `treino.py` prints it. It only reports; the exported model keeps all 42 features ([ADR 0021](decisions/0021-embedding-features-are-computed-once-per-batch-and-ollama-is-optional.md)).

**Diagnostics for the report.** `validity-report.json` also carries what a course report needs to show whether the classifier works and whether it overfits. Every metrics block (`cv`, `test` and `logo` of each result) has `confusion`: `{tp, fp, fn, tn}` at that result's threshold, with invalid as the positive class. `prCurve` is the precision-recall curve of the selected family on the 2024 test predictions (`family`, `params`, `n`, `prevalence`, and parallel lists `recall` and `precision`, at most 50 points, starting at recall 0 and precision 1). Each `grid` entry now also has `trainF1Mean` and `trainRocAucMean` (the score of the model that was fit on the training folds, measured on those same folds) beside `cvF1Mean` and `cvRocAucMean` (the out-of-fold score), so the gap between them is the overfitting. `validationCurves` holds that comparison for the selected family only, one curve per hyperparameter that varies in its grid (`k`, `max_depth`, `n_estimators` or `C`, the others held at the chosen values), as columns: `param`, `selected`, `values`, `trainF1`, `valF1`, `trainRocAuc`, `valRocAuc`. The dashboard (Treino tab) and `notebooks/treino-enem.ipynb` plot all of it. The MLflow run of the training also gets them as images (`graficos/` artifacts, drawn by `src/mlflow/graficos.py`): confusion matrices with counts and row fractions, the precision-recall curve and the train-vs-validation curves. Reports written before these keys existed still load: the dashboard shows an empty-state message for the missing parts and nothing else changes. These keys only report; they do not change the choice of model or the exported file.

**What the app reproduces, and how it is checked.** The exported JSON lists the features the model reads (`featureNames`: the 8 embedding features, then the 34 lexical ones of `src/enem/atributos_lexicais.py`), and the app builds that vector by name ([Logbook ADR 0036](https://github.com/Logbook-Team/Logbook/blob/main/docs/decisions/0036-the-enem-model-declares-its-features-and-the-app-computes-them.md)). Python is the source of truth for both the model and the lexical features. Two fixtures carry that contract to the Logbook, and they must be regenerated and committed there whenever a family, a feature or a lexical rule changes:

```bash
python3 src/enem/paridade.py \
  --saida ../Logbook/internal/ml/validity/testdata/sklearn-paridade.json \
  --lexicais ../Logbook/internal/ml/validity/testdata/lexical-paridade.json
```

`sklearn-paridade.json` has one exported model per family, LightGBM and XGBoost included, with the probability the library gave for the same rows. `lexical-paridade.json` has silver items and hand-written edge cases with the lexical features of `atributos_do_app`, which is what the app computes (the alternatives get the generator's style first). The Go tests `TestClassifiersScoreLikeTheirLibrary` and `TestLexicalFeaturesMatchPython` fail when the two sides disagree.

## RF06 — Filter in the app (the ENEM model)

```bash
# 1. (here) The training also writes data/enem-eval.json: with and without the model on 2024 (held out)
python3 src/pipeline/run.py

# 2. (Logbook) Pack the trained classifier with the ENEM questions into the downloadable model
go run ./cmd/logbook-ml enem-model-pack
# prints the file (data/enem-model.json.gz) and its sha256
```

`enem-eval.json` compares serving every derived question (no model) with serving only those the classifier approves, against the human `questao_valida` labels of the chosen split: share of invalid questions among those served in each case, share of valid questions the model keeps, and share of invalid ones it blocks. The result is marked synthetic because the questions are LLM-generated, even though the labels are human.

In the app, `enemstudy.ModelFilter` reads the classifier from the downloaded model at each check and runs `validity.NewFilter(classifier, embedder).Check(ctx, base, pairs)`, which returns one verdict per derived pair, in order: `approved` or `rejected` with P(invalid) and the classifier id (`family params`), using the exported `Threshold`. Features come from `validity.PairFeatures`, the same code `classify-features` exports for training. With embeddings unavailable, or a model file that cannot be read, every pair is `unfiltered` and the call still succeeds, so the quiz is never blocked. The quiz and flashcard flows (RF05/RF07) store the verdict with each derived question and never use `rejected` ones.

### Measuring the filter with fresh generation

`src/enem/avaliacao_real.py` measures the Best-of-N effect with candidates generated for the run instead of a fixed pool (protocol: issue #62). Each step resumes where it stopped and writes into one folder, for example `data/evals/enem-real/2026-12-02/`:

```bash
python3 src/enem/avaliacao_real.py gerar --saida <pasta> [--limite 5] --env <.env with OPENROUTER_API_KEY>   # 5 candidates per 2024 base (two runs of the generator), OpenRouter
python3 src/enem/avaliacao_real.py julgar --saida <pasta> --env <.env with OPENCODE_KEY>                      # judge `hy4-flash` on OpenCode Go, rule `completa`
python3 src/enem/avaliacao_real.py pontuar --saida <pasta> --modelo data/validity-model.json                  # P(invalid), needs the local Ollama for the embeddings
python3 src/enem/avaliacao_real.py checagens --saida <pasta> --env <.env>                                      # second judge on 40, main judge again on 30
python3 src/enem/avaliacao_real.py lotes-existentes --saida <pasta> --lote data/input/go-sem-filtro --lote data/input/python-filtrado --env <.env>
python3 src/enem/avaliacao_real.py avaliar --saida <pasta>                                                     # results.json and summary.md, no API
```

The primary metric is the valid share of the chosen candidate (lowest P(invalid)) minus the mean valid share of the base's candidates, with a bootstrap over bases. The labels come from an AI judge, so every result is provisional. Keys are read from the environment or the given `.env` and are never printed or stored; the cost of the generator calls comes from the `usage` field of each response (`usage.jsonl`).

## Publishing the predictive models

The app downloads exactly what a build pins, so publishing is a release step plus a one-line code change:

Start from the MLflow Model Registry: promote the version to Production and run `python3 src/mlflow/registry.py release enem` (or `socratico`). For the ENEM model it copies the run's classifier to `data/releases/enem-<tag>/` and writes `release.json` with the tag, Registry version, MLflow run and this repository's commit; it prints the pack, upload, tag and code-change commands below without uploading anything (see `README.md`).

1. **ENEM model.** Both models are published on Hugging Face, because the app downloads them without signing in and this repository is private. `v1` is already published in `julsales/logbook-enem-model` (`enemmodel.HFRepo`). For a new version (`v2+`), either trigger `.github/workflows/publish-enem-model.yml` on GitHub Actions or pack `data/releases/enem-vN/validity-model.json` in the Logbook (`go run ./cmd/logbook-ml enem-model-pack -classifier ... -out ...`), upload `enem-model.json.gz`, and tag that commit (`hf upload julsales/logbook-enem-model ... enem-model.json.gz` + `hf repos tag create julsales/logbook-enem-model vN`). The app refuses a model whose `featureNames` it does not know, so pack it with a Logbook build that is at least as new as the one that will download it. Update `HFRevision` and the SHA-256 in `enemmodel.Published` (Logbook `internal/ml/enemmodel/enemmodel.go`).
2. **Socratic model.** `julsales/logbook-socratic-qwen3-1.7b` (`Q4_K_M`) is already published and `socratic.Published = true` in Logbook (`internal/ml/socratic/socratic.go`). To publish a new build, run `./src/socratic/reproduzir.sh --publish --tag vN` (or `src/socratic/export.sh --publish` + `hf repos tag create julsales/logbook-socratic-qwen3-1.7b vN`). Without it downloaded, Socratic mode uses the selected chat model with the current instruction.

## RF09 + RF10 + RF11 — The Socratic model (training, evaluation, and blind rating)

**Training (GPU NVIDIA, ≥ 6 GB VRAM):** `./src/socratic/reproduzir.sh` runs the full pipeline (dialogue generation if missing, QLoRA on Qwen3-1.7B, merge, GGUF Q4_K_M export, and Ollama registration; use `--docker` for the GPU container or `--publish --tag vN` to push to Hugging Face). Step by step:

```bash
pip install -r src/socratic/requirements.txt
python3 src/socratic/traduzir_enem.py                                 # ENEM text questions in English -> data/enem-en/ (OPENCODE_KEY in .env)
python3 src/socratic/gerar_dialogos.py --n 800                        # PT note format -> data/data/socratic-pt/
python3 src/socratic/gerar_dialogos.py --busca --n 800                # PT retrieval format (needs Ollama nomic-embed-text) -> data/data/socratic-pt-busca/
python3 src/socratic/gerar_dialogos.py --idioma en --n 800            # EN note format -> data/data/socratic-en/
python3 src/socratic/gerar_dialogos.py --idioma en --busca --n 800    # EN retrieval format -> data/data/socratic-en-busca/
python3 src/socratic/train.py                                         # QLoRA on all four sets -> data/model/socratic/adapter + data/socratic-train.json
src/socratic/export.sh                                                # merge, Q4_K_M GGUF, register in Ollama
```

On Windows with a 6 GB GPU, install CUDA PyTorch first (`pip install torch --index-url https://download.pytorch.org/whl/cu128`), use `--batch 1 --grad-accum 8 --max-len 2560` (peak ~4.1 GB VRAM), and drop the official `llama-<tag>-bin-win-cpu-x64.zip` binaries into `data/model/socratic/llama.cpp/build/bin/` before running `export.sh` (MinGW cannot compile `llama.cpp`). Frozen training and evaluation runs are stored in `data/evals/socratic/` and summarized in `reports/relatorio-sbc/`.

**With/without evaluation (RF10):**

```bash
# Needs Ollama running with both models pulled; runs in this repository, no Logbook code
python3 src/socratic/avaliacao.py                # 60 text-only scenarios from data/enem/2024.jsonl, stratified by area
python3 src/socratic/avaliacao.py --busca        # same with 8 retrieved chunks (also measures groundedness and "not found")
python3 src/socratic/avaliacao.py --idioma en    # English student (--nota outro keeps Portuguese ENEM stem; --busca uses translated sources)
python3 src/mlflow/log_run.py socratic-eval --artifact data/socratic-blind.csv
# or both at once: docker compose run --rm avaliacao-socratica
```

Each scenario is a real 2024 ENEM question given to the tutor as the note document (with its answer key) plus the same scripted student turn. Both conditions get the same message the app's Socratic mode sends (the app's system prompt, the Socratic instruction and the question between the note markers), sent straight to Ollama: **with** is the Socratic model (`hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M`), **without** is the base `qwen3:1.7b`. The evaluation measures the model, not the app, so it lives here next to the training. Every reply is scored automatically: it asks a question, it does not reveal the answer (the correct alternative's text or its letter), and it is in the student's language; a valid Socratic turn meets all three (reasoning blocks are ignored). `--idioma en` runs the same scenarios with an English student and the translated questions from `data/enem-en/` (`--nota outro` keeps the Portuguese question), and writes `socratic-eval-en*.json` and its own blind sheet ([ADR 0031](decisions/0031-the-socratic-model-answers-in-the-language-the-student-writes.md)). The report gives the valid-turn, question, leakage and student-language rates for each side, the discordant pairs, and the exact McNemar p-value; it is marked synthetic because the student turn is scripted. `socratic-blind.csv` holds both replies per scenario as A/B in a seeded random order with empty `nota_a`/`nota_b` columns for the blind 1–5 pedagogical rating, and `socratic-blind-key.csv` says which was which. The key is not versioned (`.gitignore`): it stays on the machine that ran the evaluation, and `src/socratic/nota_cega.py` needs that local file to unblind the scores.

**Two-person blind rating (Registry promotion criterion, ADR 0030):** two raters each score a copy of `socratic-blind.csv` (from a frozen run such as `data/evals/socratic/2026-12-08-bilingue-cega/`, built with `src/socratic/juntar_cegas.py`, or `data/evals/socratic/2026-11-26-024438-busca-pt-v3/`) in `tools/rotulagem/index.html` without seeing `socratic-blind-key.csv`:

```bash
python3 src/socratic/nota_cega.py --rodada <run-dir> --planilha rater1.csv rater2.csv --nomes Rater1 Rater2
python3 src/mlflow/log_run.py socratic-eval --dir <run-dir>
python3 src/mlflow/registry.py promover socratico <version> Staging
```

In the app, Socratic turns use the Socratic model once it is downloaded from Settings → AI and Chat → Predictive models; without it, Socratic mode uses the selected chat model with the current instruction ([ADR 0030 in the Logbook](https://github.com/Logbook-Team/Logbook/blob/main/docs/decisions/0030-socratic-mode-falls-back-to-the-current-instruction-without-the-model.md)).

## Local benchmark and demo plan B (LOG-24)

```bash
# 1. On the minimum-hardware machine, with Ollama running and qwen3:1.7b pulled:
#    time three derived questions and a Socratic tutor reply for 10 base questions
go run ./cmd/logbook-ml bench -model qwen3:1.7b -n 10 -out ../Logbook-ML/data/bench.json

# 2. (this repository) Draw the base questions, generate three derived questions per base with
#    qwen/qwen3-14b through OpenRouter (resumable; OPENROUTER_API_KEY in the environment or .env), and write the pack
python3 src/geracao/geracao.py amostra
python3 src/geracao/geracao.py gerar --modelo qwen/qwen3-14b --saida data/geracao/derived-planb.jsonl --workers 2 --limite 40
python3 src/geracao/geracao.py planb
```

`bench` records OS, architecture, CPU count, RAM and VRAM next to the timings. The targets are a median of 30 s or less for three derived questions (from `derive-report`) and 10 s or less for a tutor reply. The tutor reply uses the side chat's Socratic instructions, with the base question as the note. `bench` runs in the Logbook and writes `data/bench.json` here; freeze it in `data/evals/bench/<date>-<machine>/` with the name of the machine model, and log it with `python3 src/mlflow/log_run.py bench`.

`geracao.py planb` (the old `planb-pack` of the Logbook) picks 20 base questions whose `qwen/qwen3-14b` triple has a valid format, is diverse and kept all three items, stratified by area with a fixed seed (5 per area). It writes one Markdown note per question: the base question, its alternatives, the answer key, and the three `Q:`/`A:` pairs marked as synthetic. Import the folder through the app's folder picker, and the demo then shows ENEM questions and derived questions without live generation. The rehearsal steps are in [`sr2-rehearsal.md`](sr2-rehearsal.md).

The committed pack in `data/plan-b/` was generated by **`qwen/qwen3-14b`** (OpenRouter), the app-catalog Qwen used for the training dataset, and each note names that model above its derived questions ([ADR 0020](decisions/0020-the-demo-plan-b-pack-is-generated-offline-by-qwen3-14b.md)). The minimum model could not fill the pack: `qwen3:1.7b` kept about 12% of its items through the generator's checks, and `llama3.2:3b` kept 3 of 24 on 8 base questions, far from the 5 full triples per area the pack needs. `qwen/qwen3-14b` kept 140 of 231 items (61%): humanas 20/30 (67%), linguagens 24/30 (80%), matemática 37/60 (62%) and natureza 59/111 (53%). Natureza and matemática needed more base questions (the 40-question first pass gave 0 and 3 full triples), so the extra generations ran on those areas only (77 generations, 330 API calls). The demo still never calls a model live: the pack is offline content, and the live part of the demo keeps `qwen3:1.7b` as the minimum model. The derived questions are synthetic and must be reviewed by a person before the demo.
