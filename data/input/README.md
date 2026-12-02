# data/input

Os dados que o pipeline principal lê. Para treinar com outros dados, troque o que está aqui e rode o mesmo comando:

```bash
docker compose up --build      # ou: python3 src/pipeline/run.py
```

Cada **subpasta é um lote** (o nome da pasta é o nome do lote nos relatórios):

| Arquivo | Obrigatório | O que é |
| --- | --- | --- |
| `labelled.jsonl` (ou `labelled-silver.jsonl`) | sim | um item derivado por linha: `itemId`, `baseId`, `split` (`dev` ou `test`), `area`, `question`, `answer`, `questaoValida` e, para silver, `"labelSource": "silver"`. Os campos do juiz (`judgeCriteria`, `judgeCommandAgrees`, `judgeKeepsArea`, `judgeCopiedText`, `judgeQuality`) são opcionais e definem o rótulo (veja abaixo) |
| `base-questions.jsonl` | sim | as questões-base do ENEM do lote (`split` e `question` com `id`, `stem`, `alternatives`, `answerKey`) |
| `features.jsonl` | não | cache dos 8 atributos de embedding por `itemId`. O pipeline cria e completa sozinho; só os itens que não estão aqui chamam o Ollama |

Regras:

- Rótulos **silver** (veredito de LLM) e **humanos** não se misturam na mesma execução: o pipeline para com um aviso. Silver só testa o pipeline (ADR 0015).
- Para usar outra pasta sem mexer nesta: `INPUT_DIR=data/meus-lotes docker compose up --build`.
- **Quem é inválida.** Se a linha traz os cinco campos do juiz, o pipeline aplica a regra `completa` a eles (ADR 0019): válida só se os quatro critérios (`consistente_gabarito`, `mesmo_conteudo`, `independente`, `resposta_unica`), o comando completo (`judgeCommandAgrees`) e a habilidade da área (`judgeKeepsArea`) valem, o texto-base não foi copiado (`judgeCopiedText` falso) e a nota de qualidade é 2 ou 3. Sem esses campos, vale o `questaoValida` da linha. Nesse caso, `questaoValida` é ignorado: depois de mudar os campos do juiz (ou `judgements.jsonl`), rode `python3 src/enem/juiz.py reaplicar data/input/<lote>` para manter `questaoValida` igual, sem chamar nenhuma API. O estado da execução (`regraDoRotulo`) e o painel dizem qual regra foi usada.
- Para re-rotular um item sem campos do juiz, edite `questaoValida` e rode de novo; nada é recalculado nos atributos de embedding.
- Itens novos precisam do Ollama com `nomic-embed-text`. No Docker Compose ele sobe sozinho; sem Docker, use `serve.sh` e `ollama pull nomic-embed-text`.
- `python3 src/enem/embeddings.py verificar data/input/<lote>` recalcula 5 itens e compara com os atributos que o `classify-features` do Logbook gravou no `features.jsonl` do lote.

Os lotes que vêm no repositório (`lote-14b-juiz` e `lote-py-juiz`) têm rótulos silver do juiz `tencent/hy4-flash` (veja `data/silver/README.md`). Pela regra completa, 38 das 438 questões do `lote-14b-juiz` e 276 das 363 do `lote-py-juiz` são válidas.
