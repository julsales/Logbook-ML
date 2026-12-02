# data/input

Os dados que o pipeline principal lê. Para treinar com outros dados, troque o que está aqui e rode o mesmo comando:

```bash
docker compose up --build      # ou: python3 src/pipeline/run.py
```

Cada **subpasta é um lote** (o nome da pasta é o nome do lote nos relatórios):

| Arquivo | Obrigatório | O que é |
| --- | --- | --- |
| `labelled.jsonl` (ou `labelled-silver.jsonl`) | sim | um item derivado por linha: `itemId`, `baseId`, `split` (`dev` ou `test`), `area`, `question`, `answer`, `questaoValida` e, para silver, `"labelSource": "silver"` |
| `base-questions.jsonl` | sim | as questões-base do ENEM do lote (`split` e `question` com `id`, `stem`, `alternatives`, `answerKey`) |
| `features.jsonl` | não | cache dos 8 atributos de embedding por `itemId`. O pipeline cria e completa sozinho; só os itens que não estão aqui chamam o Ollama |
| `lote.json` | não | nome legível e descrição do lote para o dashboard: `nome`, `descricao`, `gerador`, `modelo`, `filtro_previo`, `juiz` (todos opcionais). O pipeline ignora este arquivo; sem ele, o dashboard usa o nome da pasta |

Regras:

- Rótulos **silver** (veredito de LLM) e **humanos** não se misturam na mesma execução: o pipeline para com um aviso. Silver só testa o pipeline (ADR 0015).
- Para usar outra pasta sem mexer nesta: `INPUT_DIR=data/meus-lotes docker compose up --build`.
- Para re-rotular um item, edite `questaoValida` e rode de novo; nada é recalculado nos atributos de embedding.
- Itens novos precisam do Ollama com `nomic-embed-text`. No Docker Compose ele sobe sozinho; sem Docker, use `serve.sh` e `ollama pull nomic-embed-text`.
- `python3 src/enem/embeddings.py verificar data/input/<lote>` recalcula 5 itens e compara com os atributos que o `classify-features` do Logbook gravou no `features.jsonl` do lote.

Os lotes que vêm no repositório (`go-sem-filtro` e `python-filtrado`) têm rótulos silver do juiz `tencent/hy4-flash` (veja `data/silver/README.md`).
