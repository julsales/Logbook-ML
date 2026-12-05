# Filter evaluation with real generation (2026-12-02)

**Provisional.** The labels come from an AI judge, not from people. The protocol was written before any candidate existed, in issue #62 (Linear LOG-56); the measurement ran once and was not repeated to improve results.

## What was measured

- 123 usable 2024 base questions (text only, five alternatives), 5 fresh candidates each (615), generated with `qwen/qwen3-14b` through OpenRouter by the Python generator in `src/geracao` (two runs per base, the first five items in generation order; no DeepSeek verifier; items rejected by the code checks are kept and marked in `codeRejected`).
- Judge: `tencent/hy4-flash` through OpenCode Go (model id `hy4-flash`), rule `completa`, all 615 candidates.
- Classifier: `data/validity-model.json` from the retrain of PR #60 (logistic regression, C=0.1, 42 features, sha256 in `model.json`). Threshold fixed in the issue before generating: 0.17731965861512142 (Python-batch dev data only).
- Primary metric: within each base, the valid share of the candidate with the lowest P(invalid) minus the mean valid share of the 5 candidates; bootstrap over bases (1000 resamples, seed 20261202).

## Result

See `summary.md` and `results.json`. In short: primary metric +0.132 (95% interval 0.067 to 0.195), which meets the success criterion (lower end above 0); within-base pair AUC 0.74; with 3 random candidates +0.095 (0.041 to 0.152).

## Things to read it with

- The judge is not people. The OpenCode judge agrees with the stored OpenRouter verdicts of the training batches on 83% of 30 re-judged items on the full rule (kappa 0.66; `judge-comparison-existing-batches.json`), below the 90% hoped for. Run twice on the same 30 new candidates it agrees with itself on 93% (kappa 0.86). The cross-family check on the same 40 candidates, with DeepSeek (`deepseek-v4.1-flash`, the cheapest DeepSeek on the OpenCode Go plan), agrees with the main judge on 87.5% (kappa 0.73) and calls 16 of them valid against 13 for the main judge; per field: key 93%, same content 93%, independent 100%, single answer 93%, command 90%, area 97%, copy 100%, quality grade 80% (grade 2 or more: 85%). This replaces the first cross-family check, `glm-5.3-flash`, which agreed on only 52.5% (kappa 0.19) and called 30 of the 40 valid; it is kept in `judgements-juiz2.jsonl` as a superseded result. Even so, the valid share depends on the judge, and the effect is measured for this judge.
- A candidate that the classifier cannot featurize (one candidate has a single alternative) gets P(invalid) = 1; this rule was added to the protocol before any score was computed.
- 3 candidates failed the judge call once (an unexpected answer format) and were judged again; the failed lines stay in `judgements.jsonl` and are ignored.
- The app today filters item by item with the Go generator; there is no Best-of-N or fallback yet (ADR 0016 is not implemented), so this measures the selection policy, not what students see.

## Cost

- Generation (OpenRouter, from the `usage` field of each response): US$ 0.343 for 920 calls recorded, plus the part lost when the first process was restarted to add workers (generations 11 to 51; about US$ 0.07 estimated from the 5-base dry run). Total about US$ 0.41.
- Judge (OpenCode Go plan, the API reports no cost): about 0.86 million input and 3.0 million output tokens across the 615 candidates, the 30 re-judged old items and the 30 repeated candidates; 40 calls (about 46 thousand input tokens, 19 thousand output) to the superseded `glm-5.3-flash` check and 41 calls (about 48 thousand input, 178 thousand output) to the DeepSeek check. `usage.jsonl` also holds 100 failed calls from the first dry-run attempt with a model id that does not exist on OpenCode Go (`hy4-flash-free`); they cost nothing.

## Files

`candidates.jsonl` (the 615 candidates), `judgements.jsonl` (main judge; `-deepseek`, `-juiz2` (superseded glm), `-repetido`, `-lotes-existentes` for the checks), `scores.jsonl` (P(invalid)), `model.json`, `usage.jsonl`, `results.json`, `summary.md`, `bases-ids.txt`, `run-log.txt`. `generations.jsonl` (1.2 MB) is the raw generator output, committed so the candidates can be traced.
