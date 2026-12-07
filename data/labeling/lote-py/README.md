# Labeling sheets of the `lote-py` batch

| File | What it is |
| --- | --- |
| `items.jsonl` | The generated derived questions of the batch. |
| `sheet-a.csv`, `sheet-b.csv` | Blank sheets with all 366 items, one per rater. |
| `pilot-a.csv`, `pilot-b.csv` | The 60 pilot items, labeled blind by each rater. |
| `pilot-b-calibrado.csv` | A calibrated copy of B's pilot labels. Label columns are blank; the suggested labels are in `pre_*` and the changes against B are in `pre_motivo`. `pilot-b.csv` is untouched. |
| `pre-rotulos.csv` | The 306 items outside the pilot with a suggested label and a one-line reason each (`pre_*`, `pre_motivo`). Label columns are blank. |

Open the pre-label files in `tools/rotulagem/index.html`: each item shows the suggestion and its reason, and you accept it (key `A`) or answer something else. Only your answers count as labels ([0023](../../../docs/decisions/0023-assistant-pre-labels-are-suggestions-that-a-human-confirms.md)). The AI judge is not a reference for these labels.
