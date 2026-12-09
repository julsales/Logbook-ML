# 0029. The filter reads a local LLM judge paired with the generator

- Status: Accepted
- Date: 2026-12-08

## Context

On the human-reviewed `lote-py` labels the filter learned almost nothing from text features (grouped-CV ROC-AUC ~0.50, 2024 test ~0.56), and the solver of [0026](0026-the-llm-solver-signal-is-a-study-feature.md) only added a little: it picks the generator's key on 95% of the items, including 23 of the 25 items whose key is wrong. A diagnosis on 2026-12-08 found the bottleneck is the features, not the data size (the learning curve is flat past 50% of dev). The errors that make an item invalid are semantic: two defensible alternatives (69 of 142 invalid items), a subtly wrong key, a command disconnected from the text, a skill outside the Matriz. The literature reaches the same place: item-flaw detection uses an LLM judge with a rubric, often a panel, and a trained model on top of its signals (overgenerate-and-rank; ambiguity detection from sampled answers).

Stored verdicts of the judge prompt of `src/enem/juiz.py` (the old silver judge, which did not make the human labels, [0023](0023-assistant-pre-labels-are-suggestions-that-a-human-confirms.md)) were tested as features, area + judge, logistic regression, labels of a66d249:

| Judge | Runs locally | Grouped CV | 2024 test [95% CI] | Pilot items where raters A and B agree (30) |
|---|---|---|---|---|
| none (area prior) | - | 0.46 | 0.57 [0.44-0.71] | 0.44 |
| hy4-flash (API) | no | 0.72 | 0.72 [0.60-0.84] | 0.68 |
| qwen3-14b | yes | 0.57 | 0.68 [0.56-0.81] | 0.59 |
| llama-3.1-8b | yes | 0.50 | 0.66 [0.53-0.79] | 0.59 |
| ministral-8b | yes | 0.56 | 0.63 [0.49-0.76] | 0.57 |
| panel of the 4 local ones | yes, 4 models | 0.58 | 0.70 [0.56-0.82] | 0.71 |

A judge of the generator's own family is lenient (qwen3-14b fails 68 items, the labels have 142 invalid). Using a judge only at training time, as a teacher for the text-only model, did not help (2024 test 0.48 to 0.59). Part of the hy4 gain may be LLM agreeing with LLM (the rubric reviews moved labels towards it); against rater A alone no judge helps. Julia decided (2026-12-08) that the app keeps the judge: the app is local, so it calls a light local judge from another family than the generator, and the downloaded classifier decides.

## Decision

- Judge verdicts live in `juizes/<judge>.jsonl` inside each batch folder, one line per item, as `src/enem/juiz.py rotular` writes them (`--provedor ollama` runs a local judge; the prompt is unchanged, its version is the first 12 hex of the SHA-256 of `INSTRUCOES_JUIZ`).
- `ATRIBUTOS_JUIZ=<judge>` appends 11 features named `juiz_<field>` (`src/enem/atributos_juiz.py`: the 4 criteria, command, area, copy, quality, number of correct alternatives, key among them, no verdict). Names do not carry the judge, so the app can use any paired judge; the trained `validity-model.json` gets a `juiz` block with the judge, its Ollama tag, the prompt version and the field order.
- The default judge is `qwen3-14b` (`qwen3:14b`) with reasoning on (Julia, 2026-12-08), paired with generators of other families (Llama, Gemma, Mistral); Qwen generators have no paired judge with signal yet. `llama-3.1-8b` was the first pair, but on dev it does not separate valid from invalid (served items 37% invalid vs 40% without filter). A run with one local judge follows the Staging rule below.
- Training verdicts must come out the way the app calls the judge. The `qwen3-14b` verdicts were made with reasoning on; the same judge with reasoning off agrees on 80% of the items and loses the signal (area + judge CV 0.50, test 0.48; kept as the study judge `qwen3-14b-sem-raciocinio`). The `juiz` block carries `raciocinio` (from the `pensar` field of the verdicts), and the app sets thinking from it.
- The decision threshold comes from a target accept rate (`REGRA_LIMIAR=aceite`, `ACEITE_ALVO=0.80`): the threshold that accepts 80% of the dev items, out of fold. The old rule (best F1 with invalid recall ≥ 0.80, still `REGRA_LIMIAR=recall`) rejected ~90% with a weak signal, so the app almost always served the original question. The report and `validity-model.json` carry `thresholdRule` and `acceptRateTarget`; with this rule, Staging asks the model to beat the baselines and accept at least half of the 2024 test.
- `src/enem/compara_juizes.py` writes `juizes-report.json` (each stored judge against the human labels), shown in the dashboard tab "Juízes".
- `ATRIBUTOS_JUIZ=painel` (or a comma list) trains on several judges with names `juiz_<judge>_<field>`, and `hy4-flash` is an API judge: both are study runs and never go to Staging, like [0025](0025-error-type-flags-are-opt-in-and-training-only.md) and [0026](0026-the-llm-solver-signal-is-a-study-feature.md).
- The verdicts for `lote-py` came from OpenRouter on 2026-12-08 (qwen3-14b 363 items, llama-3.1-8b 361, ministral-8b 352, gemma-3-12b 198, cut by the key's spending limit), and hy4-flash from `data/input/python-filtrado/judgements.jsonl`. A missing verdict counts as `sem_veredito = 1`.

## Consequences

- The filter has signal for the first time on human labels, about 0.66-0.70 ROC-AUC on the 2024 test with a local judge, against 0.57 for the prior. The 2024 test has 24 invalid items, so its interval is about ±0.13, and it has been read many times: the numbers are exploratory.
- The app must call the paired judge through Ollama for each generated item (about 20 s per item for qwen3-14b on an RTX 5060 Ti), so it runs in the background and the app keeps the fallback to the original question ([0016](0016-the-app-serves-the-best-of-n-candidates-with-a-fallback-to-the-original-question.md)). Without the judge model installed, ENEM generation asks the user to download it.
- In the full pipeline (42 text features + judge, six families) the text features add noise. With `llama-3.1-8b`: grouped CV 0.49-0.58, 2024 test 0.59-0.64 (LightGBM selected); with `qwen3-14b`: CV 0.57-0.64, test up to 0.70 (logistic regression); with the panel: test up to 0.76. The pair is chosen for being light and of another family, not for the best number: it can change once lighter judges are measured.
- Lighter judges (3-4B, OpenRouter, 2026-12-08) give no reliable signal: gemma-3-4b 0.55 on the 2024 test (fails 360 of 363), ministral-3b 0.62 [0.47-0.78] but 0.38 on the pilot consensus; llama-3.2-3b could not be measured. About 8B is the floor.
- With `qwen3-14b` and the accept-rate threshold the full pipeline selects a decision tree (grouped CV ROC-AUC 0.64, 2024 test 0.54, accepts 83% of the test, invalid served 32.8% vs 34.3% without the model). The filter is honest now but weak: most of the value of the judge is still exploratory.
- Ollama runs `qwen3:14b` in Q4, while the training verdicts came from OpenRouter; whether the local judge agrees with them is not measured yet.
