# 0025. Error-type flags are opt-in and training-only

- Status: Accepted
- Date: 2026-12-08

## Context

Trained on the human-reviewed labels of `lote-py` ([0024](0024-lote-py-labels-are-the-assistant-pre-labels-accepted-in-bulk-after-review.md)), the validity filter learns nothing: every family stays between 0.50 and 0.56 ROC-AUC in the grouped CV, the selected model rejects more than 80% of the items and none beats the baselines. Of the 114 invalid items, more than half fail `resposta_unica` (a wrong key or two defensible alternatives), which none of the 42 features measures. Julia chose (2026-12-08, Linear LOG-69) to look for cheap features aimed at each common error before training again, and, for the deadline, to keep the work in Python training only.

## Decision

- `src/enem/atributos_erros.py` computes 11 flags from the item text and its base question only: a numeric alternative that is another one rounded, a numeric key of zero, a figure of speech named in the key or in the alternatives, a command outside the ENEM matrix (derivative, instantaneous rate, continuous average, a named law, centrifugal force, escape velocity), a century, decade, year or period in the command or alternatives that the base text does not contain, command words missing from the base text, the longest run of the key found in the new command and in the original command, and pairs of near-identical alternatives.
- Asking for historical context is not a flag. The Matriz de Referência do ENEM (Inep, Ciências Humanas H1, H3, H15) requires it; the flag is a period or event that the base text does not support.
- **The flags are off by default.** `ATRIBUTOS_ERROS=1` appends them after the 34 lexical features. The app (Logbook, Go) does not compute them, so a model trained with them is for study and must not be promoted or released until they are ported with a parity fixture (LOG-69).

## Consequences

- On the human batch the flags do not change the picture: grouped-CV ROC-AUC stays between 0.51 and 0.56 with them, and the pipeline still reports no signal beyond the area prior. As a rule (reject when any flag fires), they catch 20 of the 94 invalid dev items with 69% precision against a 32% invalid rate; that figure is optimistic because the flags were written after reading these items.
- The open problem is ambiguous or wrong keys. A solver signal (a stronger model answering the item) and the matrix skill of each base question (`CO_HABILIDADE`) are the next candidates, both outside this deadline.
