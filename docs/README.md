# ML track — how to run

Overview of this repository (what is Go, what is Python, training and dashboard): [`README.md`](../README.md). Every `data/...` path below is the default output folder of the commands.

Requirements from the group and from the course, with the decisions on where they differ and the gap analysis: [`requisitos.md`](requisitos.md).

RF08 retrieval and human answer evaluation is documented in [`rag/README.md`](rag/README.md): corpus indexing, annotation preparation, `rag-eval`, and `rag-score`.

Operational guide for the offline steps of the ML track. ML code lives in this repository: the Go module in `src/ml/` (imported by the app) and the CLI in `src/logbook-ml`. The app side (`app_ml.go`, `internal/enemstudy`, `internal/studystats`, `frontend/src/ml/`) is in the Logbook. The contract (targets, splits, metrics) is [`specs/features/ml-track.md`](https://github.com/Logbook-Team/Logbook/blob/main/specs/features/ml-track.md); the source proposal is [`docs/Logbook_Revisao_SR1.pdf`](Logbook_Revisao_SR1.pdf).

All steps run through `logbook-ml`, which reuses the app's internal packages and the local Ollama runtime. Experiments use their own workspace (`data/workspace.sqlite3` by default, ignored by git), never the student's real workspace. Run `bin/logbook-ml` to list commands.

## RF01 — ENEM questions and the retrieval submodel

```bash
# 1. Download maritaca-ai/enem (needs internet access to huggingface.co)
python3 src/enem/enem_dataset.py --out data/enem

# 2. Import the text-only questions and embed them with the app's embedding model (needs Ollama running)
bin/logbook-ml enem-import -dir data/enem

# 3. Retrieve the ENEM questions closest to some study content
bin/logbook-ml enem-retrieve -query "fotossíntese e respiração celular" -k 8
```

`src/enem/enem_dataset.py` merges three Hugging Face datasets into one file per edition, with an explicit `area` on every record: `maritaca-ai/enem` (2022–2024, preferred where editions overlap), `rlimazzz/enem-2025-d1/d2-multimodal` (2025) and `eduagarcia/enem_challenge` (2009–2017; its second 2016 application is kept as `aplicacao2_questao_NN`). Areas of the older editions come from the question number in each edition's block order (2009: Natureza, Humanas, Linguagens, Matemática; 2010–2016: Humanas, Natureza, Linguagens, Matemática; from 2017: Linguagens, Humanas, Natureza, Matemática), checked by embedding each block against the 2022–2025 areas. `MANIFEST.json` lists counts per edition, source and area: 1,662 text-only questions (humanas 535, linguagens 464, natureza 361, matemática 302). The merged files are versioned in `data/enem/`, so runs do not depend on the sources staying online; rerun the script only to refresh them. `enem-import` prints the stored count per edition and area. Records marked `IU` (image understanding), with figures or image placeholders, are skipped. The `ledor` flag only says the question also appears in the screen-reader edition, so those records are kept. Area comes from an explicit `area` field when present, otherwise from the standard ENEM question numbering. Retrieval searches only the development editions (2009–2017, 2022, 2023, 2025) by default; pass `-years 2024` (or another list) to search the test edition explicitly, and `-area natureza` to restrict the area.

## RF05 + RF07 — ENEM questions in the app

No CLI step. The app ships without any ENEM data. ENEM features appear only after the user downloads the **ENEM model** in Settings → AI and Chat → "Predictive models": one file with the questao_valida classifier (RF04/RF06) and the text-only ENEM questions it checks against, built with `enem-model-pack` below. Downloading verifies the published SHA-256, then stores the questions in the workspace and embeds them in a background job (a workspace opened later gets them on its first generation). In a note's Quiz tab, "Generate from ENEM questions" derives questions with the selected chat model; "Questões do ENEM" starts a quiz from them. The Flashcards tab turns chosen pairs into FSRS cards after confirmation. Every ENEM surface carries an "ML" badge. Derived rows live in `enem_derived_questions` (migration 008) with the RF06 verdict columns `p_invalid`, `filter_decision`, `filter_model`; `internal/enemstudy (Logbook).Filter` is the consumer side of the RF06 contract, implemented by `validity.Filter`.

## RF12 — Student indicators

No CLI step. With the ENEM model downloaded, the Study view (sidebar → Study) shows retention, mean FSRS retrievability and ENEM quiz accuracy per area, and the FSRS log loss versus a constant prediction over the real review log, whenever there are no cards due or a session ends. `internal/studystats (Logbook)` computes it from `review_logs`, `review_items`, `flashcards.enem_area` and `quiz_questions.enem_area`.

## RF02 — Derived questions

```bash
# 1. Draw the base questions: 100 from the development editions (2009–2017, 2022, 2023, 2025) and 48 from 2024 (test), stratified by area
bin/logbook-ml derive-sample

# 2. Generate three derived questions per base question with each model (resumable; Ctrl-C keeps progress)
bin/logbook-ml derive-generate -models qwen3:4b,qwen3:1.7b

# 3. Format (≥95%), diversity (≥90%), and latency (median ≤30 s) per model
bin/logbook-ml derive-report
```

Derived questions are multiple choice, ENEM style: a self-contained question, five alternatives A–E with plausible distractors, and the letter of the one correct alternative. This is a deliberate decision by Julia on 2026-11-10, after reviewing a trial of open question/answer pairs: the proposal (`docs/Logbook_Revisao_SR1.pdf`, Section 3) says each derived question has "pergunta e resposta", and the open pairs read as incomplete next to ENEM items. The answer is still recorded as the correct alternative's text, so features, the quiz and flashcards keep reading a question and its answer.

`derive-generate` writes them in stages (`src/ml/derived/staged.go`), with Ollama's JSON-schema output and the model's reasoning on in every stage (turning it off made items much worse in the 10-question trial):

1. The model reads the base question and writes three sibling items on the **same original support text** (the ENEM passage, poem, report or problem situation, split from the command by `derived.SplitStem`): each has a new ENEM-style command aimed at a different reading skill (author's intent, linguistic or argumentative resource, function of a passage, inference, historical or social context, or another quantity in the same problem), the correct answer, the passage that justifies it, and a one-line justification. The support text is never rewritten, so no invented quotes or facts reach the item, and every item carries it as `context`. Any arithmetic goes in an `expressao` field that `derived.Eval` computes (numbers, `+ - * /` and parentheses only; nothing the model writes is executed).
2. The model writes four distractors per question; for computed answers the code builds them from typical calculation errors instead (`derived.NumericDistractors`: forgotten factor, inverted operation, unit slip, order of magnitude), with the same unit.
3. The code shuffles the five alternatives (reproducibly, seeded by model, base id and index) and records the key, so the key is correct by construction.
4. Checks: the cited passage must exist in the support text (`derived.QuoteIn`, except for computed answers), all alternatives share one style (`derived.StyleAlternative`, so the key cannot stand out), no empty or repeated alternative, none copied from the exam or reused from another derived question (one retry of step 2), no distractor at or above cosine 0.93 to the key with `nomic-embed-text` (`-similarity`), and a blind self-check where the model solves the item, with its support text, and must pick the key and say only one alternative is correct.

Offline, the generator can run through OpenRouter instead of local Ollama: `derive-generate -api qwen/qwen3-14b -models qwen3:14b -workers 16` (the key is `OPENROUTER_API_KEY` in the environment or in `.env`, which git ignores). `qwen3:14b` is in the app's model catalog, so its items still represent what the app generates. Then `derive-verify` re-judges every item with an external verifier (default `deepseek/deepseek-v4.1-flash-1017`), which sees the support text, the command and the alternatives and judges each alternative; an item passes only when exactly one alternative is correct and it is the key. Items the generator's self-check discarded are judged again, because the self-check rejects many good items; structural discards stay. Run `label-export` on the verified file.

Kept items go to `pairs`; discarded ones go to `rejected` with the reason. Each item carries `signals` (computed, expression, max similarity, self-check pick) for EDA; only the embedding similarity is cheap enough to become a classifier feature. `-workers 2` (the default) runs two base questions in parallel; more parallel contexts can fill a 16 GB GPU.

The base question travels to the model as the delimited note document, never inside the instructions. A reply counts as valid format only when it holds exactly three items, each with a non-empty question, five non-empty alternatives that do not repeat each other (after case, accent and punctuation folding), and one correct letter A–E (reasoning blocks, code fences and letter labels on the alternatives are tolerated). A triple is diverse when no two of its questions, and no two of its correct answers, reach word-set Jaccard 0.8 after case and accent folding. The answer check catches triples that only rephrase one question. The instructions ask for questions that carry the context they need, cover different aspects with different answers, vary the position of the correct alternative, and never cite the base question. Every generation is marked synthetic, since its content is LLM-generated.

## RF03 — Labelling and agreement

```bash
# 1. Blind sheets (one per annotator; no model, split, or area columns; rows shuffled). Add -pilot 60 for a pilot round:
#    60 items drawn at random with the seed, the same ones in every annotator's pilot sheet.
bin/logbook-ml label-export -annotators a,b

# 2. Each annotator fills the four 0/1 criteria in their sheet (sim/não also accepted)
#    consistente_gabarito, mesmo_conteudo, independente, resposta_unica
#    The sheet shows the derived question, its alternatives A–E and the alternative the model marked as correct;
#    resposta_unica = 1 only when exactly one alternative is correct and it is the marked one.

# 3. Agreement on questao_valida and per criterion (target κ ≥ 0.60; works on partly filled sheets).
#    Kappa is undefined when chance agreement is 1 (for example, both raters use only one constant label);
#    the report prints null/undefined and does not meet the target in that case.
bin/logbook-ml label-agreement -a data/labeling/sheet-a.csv -b data/labeling/sheet-b.csv

# 4. Final dataset; disagreements go to disagreements.csv to adjudicate, then pass it back
bin/logbook-ml label-merge -a ...sheet-a.csv -b ...sheet-b.csv -adjudication data/labeling/disagreements.csv
```

`questao_valida` is 1 only when all four criteria are 1. The merged dataset (`data/labelled.jsonl`) keeps split, area, model, and base id for the classifier, and marks every row synthetic because the questions are LLM-generated even though the labels are human.

## RF04 — questao_valida classifier

```bash
# 1. Embed each labelled question, its answer, the base stem, and the alternatives into 8 features (needs Ollama)
bin/logbook-ml classify-features

# 2. Grouped 5-fold CV on the development editions, one test on 2024, report + exported model
bin/logbook-ml classify-train
```

The positive class is **invalid**, since the app uses the classifier to discard questions. Features (`src/ml/validity/features.go`) are embedding similarities of the derived question to the stem, of the answer to the correct and to the closest wrong alternative (and their margin), of the question+answer pair to stem+key, of the question to its own answer, plus log word counts.

Compared families: two baselines (majority-class prior; a one-feature rule on answer-vs-key similarity) and Logistic Regression (L2 grid), KNN (k grid), and Decision Tree (depth grid). Folds group all derived questions of a base question together; `-folds` must be at least 2 and no greater than the number of distinct development base questions. Each learner family keeps its best configuration by mean fold F1; its decision threshold is the best out-of-fold F1 that keeps invalid recall ≥ 0.80. Baselines keep their fixed label semantics: the prior predicts the training majority class at threshold 0.5, and the similarity rule uses its fitted cut without a second recall-driven threshold adjustment. Each family is then refit on all development data and scored **once** on 2024. The exported model (`data/validity-model.json`) is the non-baseline family with the best cross-validated F1, never chosen by the test score. Reported: invalid-class F1 (primary), precision, recall, PR-AUC, Brier, whether each model beats both baselines on 2024, and whether recall ≥ 0.80. The threshold is tuned on the same out-of-fold predictions the CV F1 summarizes, so CV F1 is slightly optimistic; the 2024 score is the unbiased one.

## RF06 — Filter in the app (the ENEM model)

```bash
# 1. Pack the classifier exported by classify-train with the ENEM questions into the downloadable model
bin/logbook-ml enem-model-pack -dir data/enem
# prints the file (data/enem-model.json.gz) and its sha256

# 2. With and without the model: questions a student would be served on 2024 (held out)
bin/logbook-ml enem-eval
```

`enem-eval` compares serving every derived question (no model) with serving only those the classifier approves, against the human `questao_valida` labels of the chosen split: share of invalid questions among those served in each case, share of valid questions the model keeps, and share of invalid ones it blocks. The result is marked synthetic because the questions are LLM-generated, even though the labels are human.

In the app, `enemstudy.ModelFilter` reads the classifier from the downloaded model at each check and runs `validity.NewFilter(classifier, embedder).Check(ctx, base, pairs)`, which returns one verdict per derived pair, in order: `approved` or `rejected` with P(invalid) and the classifier id (`family params`), using the exported `Threshold`. Features come from `validity.PairFeatures`, the same code `classify-features` trains on. With embeddings unavailable, or a model file that cannot be read, every pair is `unfiltered` and the call still succeeds, so the quiz is never blocked. The quiz and flashcard flows (RF05/RF07) store the verdict with each derived question and never use `rejected` ones.

## Publishing the predictive models

The app downloads exactly what a build pins, so publishing is a release step plus a one-line code change:

Start from the MLflow Model Registry: promote the version to Production and run `python3 src/mlflow/registry.py release enem` (or `socratico`). It writes `data/releases/<model>-<tag>/release.json` with the tag, sha256, Registry version, MLflow run and Logbook commit, and prints the upload, tag and code-change commands below without uploading anything (see `README.md`).

1. **ENEM model.** Both models are published on Hugging Face, because the app downloads them without signing in and this repository is private. Create the public model repository `julsales/logbook-enem-model` (`enemmodel.HFRepo`), upload `data/releases/enem-v1/enem-model.json.gz` as `enem-model.json.gz`, and tag that commit `v1` (`enemmodel.HFRevision`), for example with `huggingface-cli upload julsales/logbook-enem-model data/releases/enem-v1/enem-model.json.gz enem-model.json.gz` followed by `huggingface-cli tag julsales/logbook-enem-model v1`. Then pass the sha256 from `release.json` to `enemmodel.Published` (`src/ml/enemmodel/enemmodel.go`). Until that value is set, the app shows the ENEM model as "Not published yet". A new model version gets a new tag and checksum.
2. **Socratic model.** Export the QLoRA-merged model as a Q4_K_M GGUF (RF09) and upload it to the Hugging Face repository `julsales/logbook-socratic-qwen3-1.7b`, so Ollama can pull `hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M`, then set `socratic.Published = true` (`src/ml/socratic/socratic.go`). Until then the app shows the Socratic model as "Not published yet" and Socratic mode stays off.

## RF10 + RF11 — The Socratic model, with and without

```bash
# Needs Ollama with both models pulled and the ENEM questions imported (enem-import)
bin/logbook-ml socratic-eval            # 60 scenarios from 2024, stratified by area
```

Each scenario is a real 2024 ENEM question given to the tutor as the note document (with its answer key) plus the same scripted student turn. Both conditions get the same current Socratic instruction: **with** is the Socratic model (`socratic.ModelID`), **without** is the base `qwen3:1.7b`. Every reply is scored automatically: it asks a question, it does not reveal the answer (the correct alternative's text or its letter), and it is in Portuguese; a valid Socratic turn meets all three (reasoning blocks are ignored). The report gives the valid-turn, question, leakage and Portuguese rates for each side, the discordant pairs, and the exact McNemar p-value; it is marked synthetic because the student turn is scripted. `socratic-blind.csv` holds both replies per scenario as A/B in a seeded random order with empty `nota_a`/`nota_b` columns for the blind 1–5 pedagogical rating, and `socratic-blind-key.csv` says which was which.

In the app, Socratic mode is disabled until the Socratic model is downloaded from Settings → AI and Chat → Predictive models; once installed, Socratic turns always use it.

## Local benchmark and demo plan B (LOG-24)

```bash
# 1. On the minimum-hardware machine, with Ollama running and qwen3:1.7b pulled:
#    time three derived questions and a Socratic tutor reply for 10 base questions
bin/logbook-ml bench -model qwen3:1.7b -n 10 -out data/bench.json

# 2. Generate the plan B derivations (resumable) and keep the valid, diverse ones
bin/logbook-ml derive-generate -models qwen3:1.7b
bin/logbook-ml planb-pack -n 20 -out data/plan-b
```

`bench` records OS, architecture, CPU count, RAM and VRAM next to the timings. The targets are a median of 30 s or less for three derived questions (from `derive-report`) and 10 s or less for a tutor reply. The tutor reply uses the side chat's Socratic instructions, with the base question as the note. Commit the JSON report under `docs/bench/` together with the name of the machine model.

`planb-pack` picks 20 base questions whose `qwen3:1.7b` triple has a valid format and is diverse, stratified by area with a fixed seed. It writes one Markdown note per question: the base question, its alternatives, the answer key, and the three `Q:`/`A:` pairs marked as synthetic. Import the folder through the app's folder picker, and the demo then shows ENEM questions and derived questions without live generation. The rehearsal steps are in [`sr2-rehearsal.md`](sr2-rehearsal.md).
