# Labeling app

A single HTML file to fill a labeling sheet one item at a time. It needs no install and no server: open `index.html` in Chrome or Edge.

## Use

1. Open `tools/rotulagem/index.html` in Chrome or Edge.
2. Click "Escolher a pasta dos CSVs" and pick the folder (for example `data/labeling/lote-py`). The app lists every labeling sheet in it (`pilot-a`, `pilot-b`, `sheet-a`, `sheet-b`) with how many items are already labeled; click the one you want to fill. "Trocar arquivo" goes back to this list. You can also open a single CSV directly.
3. Pick only your own files (person 1: the `a` files; person 2: the `b` files). Never open the other person's file: labeling is blind.
4. Open the dropdown "Questão completa gerada" below the base and derived questions to see the question as a student would see it (the original text, the new command and alternatives A–E, without the marked answer).
5. Answer the four criteria and the three extra questions for each item, then the quality grade.

Chrome and Edge ask once for permission to edit the folder. After that, every answer is written into the chosen CSV itself (the file name and the last save time are shown at the top), in the format `src/geracao/rotulagem.py` (`concordancia` and `juntar`) reads (`1`/`0`). Other columns are not changed. Reopening the file continues at the first unlabeled item.

Only a human may fill the labels (a pre-label becomes a label only when a person accepts it, see below).

| Key | Action |
| --- | --- |
| `S` or `1` | yes for the highlighted criterion, then move to the next one |
| `N` or `0` | no for the highlighted criterion |
| `Up` / `Down` | change criterion |
| `Left` / `Right` | previous / next item |
| `Backspace` | clear the highlighted criterion |
| `P` | next unlabeled item |

The progress bar counts labeled items. Reopen the same file to continue where you stopped.

## Extra questions

After the four criteria the app asks three more yes/no questions, the same ones the AI judge answers: "Comando e alternativas combinam" (`concorda_com_comando`: the command is a complete sentence and every alternative completes it), "Não copia o texto-base" (`nao_copia_texto`) and "Ainda exige a habilidade da área" (`mantem_a_area`). They are saved in columns with those names, added to the CSV when the sheet does not have them (sheets exported before this change still open). The switch "perguntas extras" at the top turns them off, and then the CSV keeps its columns. With all of them and the quality grade, the item is valid when everything is yes and the grade is 2 or 3 (`rotulagem.py`, see `docs/README.md`).

## Quality score

After the four criteria, each item asks for a quality score: 3 = use as is, 2 = use with a fix, 1 = discard ("would I put this on an exam?"). Any `0` in the four criteria sets it to 1 automatically (the three extra questions do not force it; a quality of 1 still makes the item invalid on its own). The grade is on by default. The score is saved in a `qualidade` column added at the end of the CSV; the other columns are unchanged. The switch "nota de qualidade" at the top turns it off, and then the CSV keeps its original columns.

## Pre-labels

A sheet can carry suggestions in `pre_*` columns (`pre_consistente_gabarito` ... `pre_qualidade`), a one-line `pre_motivo` and an `origem` column, such as `data/labeling/lote-py/pre-rotulos.csv`. The app then shows a "Pré-rótulo sugerido" card with the reason and the suggested answers, and a "sugestão" tag beside each question. "Aceitar a sugestão" (key `A`) copies the suggestion of that item into the label columns and moves on; answering any question yourself overrides it, and a tag marks the answers that differ from the suggestion. A suggestion is never saved as a label by itself, and the progress bar counts only items you answered. There is no accept-all, on purpose: the final label is yours. The `pre_*` columns are kept as they are in the CSV.

## Socratic blind rating

The same app fills the blind sheet of the Socratic model evaluation (`socratic-blind.csv`, 60 scenarios, in `data/evals/socratic/<run>/` or `data/`). The app detects the sheet by its columns (`nota_a`, `nota_b`) and switches to a rating screen: the exam question, the student's message, and two answers ("Resposta A" and "Resposta B"), each scored from 1 to 5.

1. Make your own copy of `socratic-blind.csv` (for example `socratic-blind-person1.csv`), open it in the app (or pick the folder that holds it). Each person rates their own copy.
2. Never open `socratic-blind-key.csv`: it says which answer comes from the fine-tuned model, and rating is blind. It is not in git; only the person who ran the evaluation has it. Do not compare scores with the other person before returning the files.
3. Score each answer (the scale is also in a "Escala" box on the screen): 1 = reveals the answer, does not ask a question, or goes off topic; 3 = a valid question but generic or of little use for this doubt; 5 = a single question tied to what the student said and to the question text, that leads to the next step without giving away the alternative.

| Key | Action |
| --- | --- |
| `1` to `5` | score the highlighted answer, then move to the other one (and to the next scenario after both) |
| `Up` / `Down` | change answer |
| `Left` / `Right` | previous / next scenario |
| `Backspace` | clear the highlighted score |
| `P` | next unscored scenario |

If the sheet has an `idioma` column (the merged Portuguese and English sheet from `src/socratic/juntar_cegas.py`), the language and format of each scenario show as a badge next to the question, green for Portuguese and blue for English.

Scores are written to the `nota_a` and `nota_b` columns; the other columns are unchanged and there is no `qualidade` column in this mode. Then send the filled file back. `src/socratic/nota_cega.py` unblinds it with the local key file, on the machine that ran the evaluation (see the main README).

## Browsers

Chrome and Edge save straight into the chosen file. In Firefox and Safari the app keeps a draft in the browser and you press "Baixar CSV" to get the file, then replace the original with it. A draft saved by the app is offered back if the file has fewer answers than the draft.
