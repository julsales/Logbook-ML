# Labeling app

A single HTML file to fill a labeling sheet one item at a time. It needs no install and no server: open `index.html` in Chrome or Edge.

## Use

1. Open `tools/rotulagem/index.html` in Chrome or Edge.
2. Click "Escolher a pasta dos CSVs" and pick the folder (for example `data/labeling/lote-14b`). The app lists every labeling sheet in it (`pilot-a`, `pilot-b`, `sheet-a`, `sheet-b`) with how many items are already labeled; click the one you want to fill. "Trocar arquivo" goes back to this list. You can also open a single CSV directly.
3. Pick only your own files (person 1: the `a` files; person 2: the `b` files). Never open the other person's file: labeling is blind.
4. Read the section "Questão completa gerada" at the top: it shows the question as a student would see it (the original text, the new command and alternatives A–E, without the marked answer). The base and derived questions follow below it for comparison.
5. Answer the four criteria for each item.

Chrome and Edge ask once for permission to edit the folder. After that, every answer is written into the chosen CSV itself (the file name and the last save time are shown at the top), in the format `label-agreement` and `label-merge` already read (`1`/`0`). Other columns are not changed. Reopening the file continues at the first unlabeled item.

Only a human may fill the labels.

| Key | Action |
| --- | --- |
| `S` or `1` | yes for the highlighted criterion, then move to the next one |
| `N` or `0` | no for the highlighted criterion |
| `Up` / `Down` | change criterion |
| `Left` / `Right` | previous / next item |
| `Backspace` | clear the highlighted criterion |
| `P` | next unlabeled item |

The progress bar counts labeled items. Reopen the same file to continue where you stopped.

## Quality score

After the four criteria, each item asks for a quality score: 3 = use as is, 2 = use with a fix, 1 = discard ("would I put this on an exam?"). Any `0` in the four criteria sets it to 1 automatically. The score is saved in a `qualidade` column added at the end of the CSV; the other columns are unchanged. The switch "nota de qualidade" at the top turns it off, and then the CSV keeps its original columns.

## Browsers

Chrome and Edge save straight into the chosen file. In Firefox and Safari the app keeps a draft in the browser and you press "Baixar CSV" to get the file, then replace the original with it. A draft saved by the app is offered back if the file has fewer answers than the draft.
