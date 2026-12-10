# Labeling sheets of the `lote-py` batch

| File | What it is |
| --- | --- |
| `items.jsonl` | The generated derived questions of the batch. |
| `sheet-a.csv`, `sheet-b.csv` | Blank sheets with all 366 items, one per rater. |
| `pilot-a.csv`, `pilot-b.csv` | The 60 pilot items, labeled blind by each rater. |
| `pilot-b-calibrado.csv` | A calibrated copy of B's pilot labels. Label columns are blank; the suggested labels are in `pre_*` and the changes against B are in `pre_motivo`. `pilot-b.csv` is untouched. |
| `pre-rotulos.csv` | The 306 items outside the pilot with a suggested label and a one-line reason each (`pre_*`, `pre_motivo`). Label columns are blank. |
| `correcoes-revisao.json` | The corrections applied to the pre-labels before they became labels: the ENEM scope audit items and the items fixed by the independent review ([0024](../../../docs/decisions/0024-lote-py-labels-are-the-assistant-pre-labels-accepted-in-bulk-after-review.md)). |
| `rotulos-finais.csv` | The final labels of all 366 items, written by `src/geracao/rotulos_finais.py`, with an `origem` column (`piloto A`, `pre-rotulo aceito`, `corrigido na revisao`, `fora do escopo do ENEM`). |

Open the pre-label files in `tools/rotulagem/index.html`: each item shows the suggestion and its reason, and you accept it (key `A`) or answer something else. Only your answers count as labels ([0023](../../../docs/decisions/0023-assistant-pre-labels-are-suggestions-that-a-human-confirms.md)). The AI judge is not a reference for these labels.

For this batch Julia accepted the reviewed pre-labels in bulk (2026-12-08), so the final labels are in `rotulos-finais.csv`, not in the label columns of the sheets ([0024](../../../docs/decisions/0024-lote-py-labels-are-the-assistant-pre-labels-accepted-in-bulk-after-review.md)).
