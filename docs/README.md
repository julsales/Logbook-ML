# ML track — how to run

The commands below run from a Logbook checkout, with this repository cloned inside it as `ml-experiments/` (see the [repository README](../README.md)). Every `ml-experiments/...` path is therefore a path in this repository.

RF08 retrieval and human answer evaluation is documented in [`rag/README.md`](rag/README.md): corpus indexing, annotation preparation, `rag-eval`, and `rag-score`.

Operational guide for the offline steps of the ML track. In the codebase, ML-track code lives in `internal/ml/`, `app_ml.go`, `frontend/src/ml/`, and `cmd/logbook-ml`. The contract (targets, splits, metrics) is [`specs/features/ml-track.md`](https://github.com/julsales/Logbook/blob/main/specs/features/ml-track.md); the source proposal is [`docs/proposal/Logbook_Revisao_SR1.pdf`](https://github.com/julsales/Logbook/blob/main/docs/proposal/Logbook_Revisao_SR1.pdf).

All steps run through `logbook-ml`, which reuses the app's internal packages and the local Ollama runtime. Experiments use their own workspace (`ml-experiments/workspace.sqlite3` by default, ignored by git), never the student's real workspace. Run `go run ./cmd/logbook-ml` to list commands.

## RF01 — ENEM questions and the retrieval submodel

```bash
# 1. Download maritaca-ai/enem (needs internet access to huggingface.co)
python3 scripts/fetch-enem-dataset.py --out ml-experiments/enem

# 2. Import the text-only questions and embed them with the app's embedding model (needs Ollama running)
go run ./cmd/logbook-ml enem-import -dir ml-experiments/enem

# 3. Retrieve the ENEM questions closest to some study content
go run ./cmd/logbook-ml enem-retrieve -query "fotossíntese e respiração celular" -k 8
```

`enem-import` prints the stored count per edition and area; the target is 393 text-only questions across 2022–2024. Records marked `IU` (image understanding), with figures or image placeholders, and screen-reader (`ledor`) duplicates are skipped. Area comes from an explicit `area` field when present, otherwise from the standard ENEM question numbering. Retrieval searches only the 2022–2023 development editions by default; pass `-years 2024` (or another list) to search the test edition explicitly, and `-area natureza` to restrict the area.

## RF05 + RF07 — ENEM questions in the app

No CLI step. The app ships without any ENEM data. ENEM features appear only after the user downloads the **ENEM model** in Settings → AI and Chat → "Predictive models": one file with the questao_valida classifier (RF04/RF06) and the text-only ENEM questions it checks against, built with `enem-model-pack` below. Downloading verifies the published SHA-256, then stores the questions in the workspace and embeds them in a background job (a workspace opened later gets them on its first generation). In a note's Quiz tab, "Generate from ENEM questions" derives questions with the selected chat model; "Questões do ENEM" starts a quiz from them. The Flashcards tab turns chosen pairs into FSRS cards after confirmation. Every ENEM surface carries an "ML" badge. Derived rows live in `enem_derived_questions` (migration 008) with the RF06 verdict columns `p_invalid`, `filter_decision`, `filter_model`; `internal/ml/enemstudy.Filter` is the consumer side of the RF06 contract, implemented by `validity.Filter`.

## RF12 — Student indicators

No CLI step. With the ENEM model downloaded, the Study view (sidebar → Study) shows retention, mean FSRS retrievability and ENEM quiz accuracy per area, and the FSRS log loss versus a constant prediction over the real review log, whenever there are no cards due or a session ends. `internal/ml/studystats` computes it from `review_logs`, `review_items`, `flashcards.enem_area` and `quiz_questions.enem_area`.

## RF02 — Derived questions

```bash
# 1. Draw the base questions: 100 from 2022–2023 (dev) and 48 from 2024 (test), stratified by area
go run ./cmd/logbook-ml derive-sample

# 2. Generate three derived questions per base question with each model (resumable; Ctrl-C keeps progress)
go run ./cmd/logbook-ml derive-generate -models qwen3:4b,qwen3:1.7b

# 3. Format (≥95%), diversity (≥90%), and latency (median ≤30 s) per model
go run ./cmd/logbook-ml derive-report
```

The base question travels to the model as the delimited note document, never inside the instructions. A reply counts as valid format only when it holds exactly three non-empty question/answer pairs (reasoning blocks and code fences are tolerated). A triple is diverse when no two of its questions reach word-set Jaccard 0.8 after case and accent folding. Every generation is marked synthetic, since its content is LLM-generated.

## RF03 — Labelling and agreement

```bash
# 1. Blind sheets (one per annotator; no model, split, or area columns; rows shuffled). Add -pilot 60 for a pilot round:
#    60 items drawn at random with the seed, the same ones in every annotator's pilot sheet.
go run ./cmd/logbook-ml label-export -annotators a,b

# 2. Each annotator fills the four 0/1 criteria in their sheet (sim/não also accepted)
#    consistente_gabarito, mesmo_conteudo, independente, resposta_unica

# 3. Agreement on questao_valida and per criterion (target κ ≥ 0.60; works on partly filled sheets).
#    Kappa is undefined when chance agreement is 1 (for example, both raters use only one constant label);
#    the report prints null/undefined and does not meet the target in that case.
go run ./cmd/logbook-ml label-agreement -a ml-experiments/labeling/sheet-a.csv -b ml-experiments/labeling/sheet-b.csv

# 4. Final dataset; disagreements go to disagreements.csv to adjudicate, then pass it back
go run ./cmd/logbook-ml label-merge -a ...sheet-a.csv -b ...sheet-b.csv -adjudication ml-experiments/labeling/disagreements.csv
```

`questao_valida` is 1 only when all four criteria are 1. The merged dataset (`ml-experiments/labelled.jsonl`) keeps split, area, model, and base id for the classifier, and marks every row synthetic because the questions are LLM-generated even though the labels are human.

## RF04 — questao_valida classifier

```bash
# 1. Embed each labelled question, its answer, the base stem, and the alternatives into 8 features (needs Ollama)
go run ./cmd/logbook-ml classify-features

# 2. Grouped 5-fold CV on 2022–2023, one test on 2024, report + exported model
go run ./cmd/logbook-ml classify-train
```

The positive class is **invalid**, since the app uses the classifier to discard questions. Features (`internal/ml/validity/features.go`) are embedding similarities of the derived question to the stem, of the answer to the correct and to the closest wrong alternative (and their margin), of the question+answer pair to stem+key, of the question to its own answer, plus log word counts.

Compared families: two baselines (majority-class prior; a one-feature rule on answer-vs-key similarity) and Logistic Regression (L2 grid), KNN (k grid), and Decision Tree (depth grid). Folds group all derived questions of a base question together; `-folds` must be at least 2 and no greater than the number of distinct development base questions. Each learner family keeps its best configuration by mean fold F1; its decision threshold is the best out-of-fold F1 that keeps invalid recall ≥ 0.80. Baselines keep their fixed label semantics: the prior predicts the training majority class at threshold 0.5, and the similarity rule uses its fitted cut without a second recall-driven threshold adjustment. Each family is then refit on all development data and scored **once** on 2024. The exported model (`ml-experiments/validity-model.json`) is the non-baseline family with the best cross-validated F1, never chosen by the test score. Reported: invalid-class F1 (primary), precision, recall, PR-AUC, Brier, whether each model beats both baselines on 2024, and whether recall ≥ 0.80. The threshold is tuned on the same out-of-fold predictions the CV F1 summarizes, so CV F1 is slightly optimistic; the 2024 score is the unbiased one.

## RF06 — Filter in the app (the ENEM model)

```bash
# 1. Pack the classifier exported by classify-train with the ENEM questions into the downloadable model
go run ./cmd/logbook-ml enem-model-pack -dir ml-experiments/enem
# prints the file (ml-experiments/enem-model.json.gz) and its sha256

# 2. With and without the model: questions a student would be served on 2024 (held out)
go run ./cmd/logbook-ml enem-eval
```

`enem-eval` compares serving every derived question (no model) with serving only those the classifier approves, against the human `questao_valida` labels of the chosen split: share of invalid questions among those served in each case, share of valid questions the model keeps, and share of invalid ones it blocks. The result is marked synthetic because the questions are LLM-generated, even though the labels are human.

In the app, `enemstudy.ModelFilter` reads the classifier from the downloaded model at each check and runs `validity.NewFilter(classifier, embedder).Check(ctx, base, pairs)`, which returns one verdict per derived pair, in order: `approved` or `rejected` with P(invalid) and the classifier id (`family params`), using the exported `Threshold`. Features come from `validity.PairFeatures`, the same code `classify-features` trains on. With embeddings unavailable, or a model file that cannot be read, every pair is `unfiltered` and the call still succeeds, so the quiz is never blocked. The quiz and flashcard flows (RF05/RF07) store the verdict with each derived question and never use `rejected` ones.

## Publishing the predictive models

The app downloads exactly what a build pins, so publishing is a release step plus a one-line code change:

1. **ENEM model.** Upload `ml-experiments/enem-model.json.gz` as the asset `enem-model.json.gz` of the GitHub release `enem-model-v1` of this repository, then set `enemmodel.Published.SHA256` (`internal/ml/enemmodel/enemmodel.go`) to the sha256 that `enem-model-pack` printed. Until that value is set, the app shows the ENEM model as "Not published yet". A new model version gets a new release tag and checksum.
2. **Socratic model.** Export the QLoRA-merged model as a Q4_K_M GGUF (RF09) and upload it to the Hugging Face repository `julsales/logbook-socratic-qwen3-1.7b`, so Ollama can pull `hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M`, then set `socratic.Published = true` (`internal/ml/socratic/socratic.go`). Until then the app shows the Socratic model as "Not published yet" and Socratic mode stays off.

## RF10 + RF11 — The Socratic model, with and without

```bash
# Needs Ollama with both models pulled and the ENEM questions imported (enem-import)
go run ./cmd/logbook-ml socratic-eval            # 60 scenarios from 2024, stratified by area
```

Each scenario is a real 2024 ENEM question given to the tutor as the note document (with its answer key) plus the same scripted student turn. Both conditions get the same current Socratic instruction: **with** is the Socratic model (`socratic.ModelID`), **without** is the base `qwen3:1.7b`. Every reply is scored automatically: it asks a question, it does not reveal the answer (the correct alternative's text or its letter), and it is in Portuguese; a valid Socratic turn meets all three (reasoning blocks are ignored). The report gives the valid-turn, question, leakage and Portuguese rates for each side, the discordant pairs, and the exact McNemar p-value; it is marked synthetic because the student turn is scripted. `socratic-blind.csv` holds both replies per scenario as A/B in a seeded random order with empty `nota_a`/`nota_b` columns for the blind 1–5 pedagogical rating, and `socratic-blind-key.csv` says which was which.

In the app, Socratic mode is disabled until the Socratic model is downloaded from Settings → AI and Chat → Predictive models; once installed, Socratic turns always use it.

## Local benchmark and demo plan B (LOG-24)

```bash
# 1. On the minimum-hardware machine, with Ollama running and qwen3:1.7b pulled:
#    time three derived questions and a Socratic tutor reply for 10 base questions
go run ./cmd/logbook-ml bench -model qwen3:1.7b -n 10 -out ml-experiments/bench.json

# 2. Generate the plan B derivations (resumable) and keep the valid, diverse ones
go run ./cmd/logbook-ml derive-generate -models qwen3:1.7b
go run ./cmd/logbook-ml planb-pack -n 20 -out ml-experiments/plan-b
```

`bench` records OS, architecture, CPU count, RAM and VRAM next to the timings. The targets are a median of 30 s or less for three derived questions (from `derive-report`) and 10 s or less for a tutor reply. The tutor reply uses the side chat's Socratic instructions, with the base question as the note. Commit the JSON report under `evals/bench/` in this repository together with the name of the machine model.

`planb-pack` picks 20 base questions whose `qwen3:1.7b` triple has a valid format and is diverse, stratified by area with a fixed seed. It writes one Markdown note per question: the base question, its alternatives, the answer key, and the three `Q:`/`A:` pairs marked as synthetic. Import the folder through the app's folder picker, and the demo then shows ENEM questions and derived questions without live generation. The rehearsal steps are in [`sr2-rehearsal.md`](sr2-rehearsal.md).
