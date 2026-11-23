# Labeling app

A single HTML file to fill a labeling sheet one item at a time. It needs no install and no server: open `index.html` in Chrome or Edge.

## Use

1. Open `tools/rotulagem/index.html` in the browser.
2. Choose your own CSV (person 1: `pilot-a.csv` or `sheet-a.csv`; person 2: `pilot-b.csv` or `sheet-b.csv`). Never open the other person's file: labeling is blind.
3. Answer the four criteria for each item. The app writes the answers back to the same CSV after every click, in the format `label-agreement` and `label-merge` already read (`1`/`0`).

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

## Optional quality score

The switch "nota de qualidade (opcional)" adds a `qualidade` column: 3 = use as is, 2 = use with a fix, 1 = discard. Any `0` in the four criteria sets it to 1 automatically. It is off by default, and the CSV keeps its original columns until you turn it on.

## Browsers

Chrome and Edge save straight into the chosen file. In Firefox and Safari the app keeps a draft in the browser and you press "Baixar CSV" to get the file, then replace the original with it. A draft saved by the app is offered back if the file has fewer answers than the draft.
