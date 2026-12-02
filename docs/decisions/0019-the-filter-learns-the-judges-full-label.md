# 0019. The filter learns the judge's full label

- Status: Accepted
- Date: 2026-12-02

## Context

The silver label of the ENEM validity filter was the judge's `humana` rule: only the four criteria the two human raters answer (`consistente_gabarito`, `mesmo_conteudo`, `independente`, `resposta_unica`). The judge also answers whether the command is a complete sentence that all five alternatives complete (`concorda_com_comando`), whether the item still needs the skill of its area (`mantem_a_area`), whether the alternatives copy the base text (`copiaTexto`) and grades the quality from 1 to 3. All of that was stored (`judgements.jsonl`, and `judge*` fields in `labelled-silver.jsonl`) but ignored by the label, so the filter learned a weaker idea of "valid" than the one the judge applies. In the Go batch (`go-sem-filtro`, formerly `lote-14b-juiz`) that is the difference between 270 and 38 valid items out of 438. Julia asked (2026-12-02, Linear LOG-55) to train on the judge's full label.

## Decision

- **The label is the `completa` rule.** An item is valid when `consistente_gabarito`, `mesmo_conteudo`, `independente`, `resposta_unica`, `concorda_com_comando` and `mantem_a_area` are all true, `copiaTexto` is false and `qualidade` is at least 2. Quality 1 means "does not serve" for the human raters too, and a failed criterion already forces it to 1.
- **One function holds the rule.** `aplicar_regra` in `src/enem/juiz.py` is the only place the rule is written; `humana` (four criteria) and `estrita` (no quality grade) stay available there, and `judgeRules` stores all three on every labelled row. `completa` is the default of `juiz.py --regra`.
- **The pipeline derives the label from the judge fields.** When a row of `labelled*.jsonl` carries `judgeCriteria`, `judgeCommandAgrees`, `judgeKeepsArea`, `judgeCopiedText` and `judgeQuality`, `src/pipeline/run.py` applies the rule to them; otherwise it uses the row's `questaoValida`. So `questaoValida` is no longer the source of truth for batches that carry the judge fields (it is kept in agreement by `juiz.py reaplicar`), and the label never comes from the features cache. The run state records which rule defined the invalid items (`regraDoRotulo`, per batch and overall) and the dashboard explains it in plain language.
- **No new judge calls.** `juiz.py reaplicar <batch>` rewrites `questaoValida` and `judgeRule(s)` from the stored `judgements.jsonl`, which is never changed.
- **Human sheets get the same columns.** The human labeling sheets and the labeling app are extended with the same three yes/no columns and the 1-3 quality grade (separate change), with the same field names, so a human batch is read exactly like a judge batch and the same rule applies to both. A sheet with only the four criteria keeps working and is labelled by the four-criteria rule, with a note.
- **ADR 0015 is unchanged.** The label is still silver: it tests the pipeline and is never a project result, never reaches Production and never mixes with human labels.

## Consequences

- On these two batches `completa` and `estrita` give the same labels (38 and 276 valid items): the judge never gave quality 1 to an item that passed every other check. The quality grade is in the rule so that it applies to human sheets and to future judge runs; here it does not change a label.
- The valid rate drops from 62% to 9% in the Go batch (270 to 38 of 438) and from 85% to 76% in the Python batch (310 to 276 of 363). The Go batch is now almost all invalid, so batch identity predicts the label more than before; the area-and-batch prior of ADR 0017 is the baseline to read against, and the filter gain is reported per batch.
- Results of runs before this change (for example `data/silver/lote-14b-py-juiz/` and `data/evals/enem-filtro/2026-11-24-144943-final-silver/`) were trained with the `humana` label and are not comparable with new runs.
- A new batch must carry the judge fields to get the full rule; without them its own `questaoValida` is used.
