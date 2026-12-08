# Labeling rubric anchored on Inep

The labels of a derived item follow how Inep itself accepts or rejects an ENEM item. There are two sources:

- **Inep, *Guia de Elaboração e Revisão de Itens*, vol. 1 (Daeb, 2010).** It holds the rules for the texto-base, the enunciado, the gabarito and the distratores, and the revision checklist that returns or rejects an item. A copy is at https://morretes.pr.gov.br/uploads/pagina/arquivos/GuiaelaboracaoitensINEP.pdf.
- **Inep, *Matriz de Referência do ENEM*.** It defines the skills (habilidades H1 to H30) of each area. Source: https://download.inep.gov.br/download/enem/matriz_referencia.pdf.

The base question's **official key (gabarito oficial do Inep)** is the ground truth about its text. When a derived item reads the base text differently from the official key, the derived item is wrong.

## Criteria

Each column is 1 when the item would pass that part of Inep's revision, and 0 when Inep would return or reject the item for it.

| Column | 1 when | Inep anchor |
| --- | --- | --- |
| `consistente_gabarito` | The marked key is correct by the base text and by school knowledge. If the derived command asks what the original command asked, the key says what the official key says. | Guide p. 11: "O gabarito indica, inquestionavelmente, a única alternativa correta que responde à situação-problema proposta." |
| `resposta_unica` | Exactly one alternative is correct, and it is the marked one. A distractor that a good student can defend from the text makes it 0, and so does a key that is only "less wrong". | Guide p. 11: the distratores are the incorrect alternatives. The revision returns an item with more than one gabarito or none. |
| `mesmo_conteudo` | The item works on the same base text and the same content as the base question. | Guide p. 12: one texto-base can carry up to three items, each assessing a different skill. |
| `independente` | The command does not give the answer away. No alternative can be picked just because it repeats the command's words, and the command does not add information that the base text lacks. | Guide pp. 10-11: the enunciado must not add information beyond the texto-base. Checklist: the gabarito must not be more attractive than the distractors. |
| `concorda_com_comando` | The command states one clear task, and every alternative answers it or completes it grammatically. | Guide pp. 10-11: the enunciado sets a clear, objective task, as a question or a sentence the alternative completes. Checklist: alternatives with parallel syntax. |
| `nao_copia_texto` | The key is not a verbatim copy of a stretch of the base text, so that matching words alone would find it. | Checklist: the gabarito must not stand out from the distractors. The guide also asks to avoid items that only test memorization or recall. |
| `mantem_a_area` | The item needs a skill of its area in the Matriz de Referência and stays inside the matrix. Content outside it, such as derivatives, instantaneous rates, continuous averages or laws to memorize, makes it 0. Asking for historical context is valid (Ciências Humanas H1, H3, H15). Inventing a period, date or event the text does not support makes it 0. | Matriz de Referência. The revision returns an item with no matching skill in the matrix. |

`qualidade`:
- 3: the item would pass Inep's revision as it is.
- 2: it passes with small fixes, such as a light grammar slip between command and alternatives, alternatives of very different lengths, an absolute term ("sempre", "nunca") or a negative command ("exceto", "incorreto").
- 1: Inep would return or reject it. That is the case whenever any column above is 0.

An item is valid when the seven columns are 1 and `qualidade` is 2 or 3. This is the full rule of [ADR 0019](decisions/0019-the-filter-learns-the-judges-full-label.md).

## How a pre-label is written

For each item, the pre-label records:
1. The official key of the base question and whether the derived command asks the same thing.
2. Each alternative solved from the base text, saying which are correct. This sets `consistente_gabarito` and `resposta_unica`.
3. The matrix skill the item needs (for example "Matemática H16"), or "fora da matriz". This sets `mantem_a_area`.
4. The other columns and the grade.
5. `pre_motivo`: one line, in Portuguese, naming the Inep rule that failed, or "passa na revisão do Inep".

A pre-label is a suggestion. Julia confirms or corrects every item in `tools/rotulagem/index.html` ([ADR 0023](decisions/0023-assistant-pre-labels-are-suggestions-that-a-human-confirms.md)).
