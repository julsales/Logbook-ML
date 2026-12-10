# 0024. The lote-py labels are the assistant pre-labels, accepted in bulk after review

- Status: Accepted
- Date: 2026-12-08

## Context

[0023](0023-assistant-pre-labels-are-suggestions-that-a-human-confirms.md) planned that Julia would confirm or correct each of the 306 pre-labels of `lote-py` in the labeling app. She reviewed them instead as a batch: she fixed 27 items whose `pre_*` contradicted `pre_motivo`, set the rule that light grammar slips between command and alternatives only lower the quality from 3 to 2, and then (2026-12-08) accepted the pre-labels as the labels of this batch, after one more independent review. Before training she also decided that every item flagged by the ENEM scope audit is a bad item, and that asking for historical context is valid ENEM (Matriz de Referência, Ciências Humanas H1, H3, H15) while inventing that context is not.

The independent review read the 306 items again without the earlier reasons in mind (each derived question solved and each calculation redone before looking at the pre-label). It found 5 high-confidence errors that change validity (two wrong numeric keys, one item without a single correct answer, one copied key, one valid item marked invalid), 9 items whose reason contradicted their columns, and 12 medium-confidence disagreements of interpretation. Julia confirmed one of the medium ones (the "tremendo casca-grossa" item: the key would be right if it did not call it irony).

## Decision

- **The final labels of `lote-py` are not confirmed item by item.** They are: rater A's labels for the 60 pilot items, unchanged, and for the other 306 items the assistant pre-labels accepted by Julia in bulk, with the review corrections applied. This departs from 0023 for this batch only; 0023 still holds for future batches.
- The corrections are data, not edits of the pre-labels: `data/labeling/lote-py/correcoes-revisao.json` lists the 19 scope items (quality 1, and `mantem_a_area` 0 for the 9 clearly outside the matrix) and the 15 corrected items (the 5 high-confidence errors, the 9 reason contradictions and the item Julia confirmed). The 11 other medium-confidence disagreements are not applied. `pre-rotulos.csv` and `pilot-b-calibrado.csv` stay as they were suggested.
- `src/geracao/rotulos_finais.py` writes `data/labeling/lote-py/rotulos-finais.csv` (one row per item with its `origem`: `piloto A`, `pre-rotulo aceito`, `corrigido na revisao` or `fora do escopo do ENEM`) and the pipeline batch `data/input-humano/lote-py/` (`labelSource: human`, the full rule of [0019](0019-the-filter-learns-the-judges-full-label.md)). Three items have no stored embedding features and stay out of that batch, so it has 363 items (293 dev, 70 test; 249 valid, 114 invalid).
- Reports call these labels "human-reviewed assistant labels", never "two independent human raters". There is no agreement figure for them.

## Consequences

- The first training on human-reviewed labels exists and is reproducible with `INPUT_DIR=data/input-humano python3 src/pipeline/run.py`.
- The labels carry the assistant's judgment on 306 items, checked by one person in bulk and by a second review; residual errors of interpretation are likely (the 11 open medium-confidence items are one estimate of their size).
- The silver batches in `data/input/` stay the default of the pipeline, since the pipeline does not mix human and silver labels ([0015](0015-silver-labels-only-test-the-pipeline.md)).
