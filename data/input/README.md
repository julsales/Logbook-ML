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

## Os lotes que vêm no repositório

São dois lotes, e eles são **complementares**: quase não repetem questões-base (só 26 em comum; 148 e 192 bases, 314 distintas no total) e o treino usa os dois juntos. Juntos dão 801 questões derivadas: 589 de desenvolvimento (296 + 293) e 212 de teste (142 + 70). A divisão vem do campo `split` de cada linha, pelo ano da questão-base: 2024 é teste e as outras edições (2009–2017, 2022, 2023 e 2025) são desenvolvimento.

| | `go-sem-filtro` | `python-filtrado` |
| --- | --- | --- |
| Nome no dashboard | Gerador Go, sem filtro | Gerador Python, filtrado pelo DeepSeek |
| Questões derivadas | 438 (dev 296, teste 142) | 363 (dev 293, teste 70) |
| Questões-base do ENEM | 148 (100 dev, 48 teste) | 192 (156 dev, 36 teste) |
| Derivadas por base (média) | 2,96 | 1,89 |
| Por área | humanas 110, linguagens 110, matemática 110, natureza 108 | linguagens 100, humanas 87, natureza 87, matemática 89 |
| Gerador | gerador em Go do app Logbook | gerador em Python deste repositório (`src/geracao`) |
| Modelo que gerou | Qwen3 14B rodando local (Ollama, `qwen3:14b`) | Qwen3 14B pela OpenRouter (`qwen/qwen3-14b`) |
| Prompts | antes das correções de concordância comando × alternativas (Logbook #171) e dos prompts por área (Logbook #173, migrados para cá); o próprio PR #171 avisa que este lote não foi regenerado | prompts por área e com as correções; questões-base sorteadas por cota de área |
| Filtro prévio | nenhum: quase todas as cerca de 3 derivadas por base ficaram | verificador DeepSeek (`deepseek/deepseek-v4.1-flash-1017`) descartou as derivadas ruins antes do juiz; o gerador faz 3 por base (`POR_BASE` em `src/geracao/prompts.py`), então cerca de 576 viraram 363 |
| Juiz | juiz de IA `tencent/hy4-flash`, regra "humana" (os quatro critérios das pessoas) | o mesmo juiz, a mesma regra |
| Inválidas segundo o juiz | 38% (168 de 438): humanas 20%, linguagens 23%, matemática 65%, natureza 46% | 15% (53 de 363): humanas 6%, linguagens 14%, matemática 17%, natureza 22% |

Os rótulos dos dois são **rótulos do juiz de IA**, provisórios até as pessoas rotularem.

A diferença na taxa de inválidas entre os lotes **não prova qual gerador é melhor**: os dois diferem em gerador, lugar onde rodaram, filtro prévio e tamanho. Por isso o dashboard não compara um lote com o outro; ele soma os dois como um conjunto só. O que ainda falta é comparar o juiz de IA com as pessoas, quando as planilhas humanas voltarem ([#56](https://github.com/Logbook-Team/Logbook-ML/issues/56)).

Os nomes das pastas dizem como cada lote foi feito; até dezembro de 2026 eles se chamavam `lote-14b-juiz` e `lote-py-juiz` (os resultados congelados em `data/evals/` e outros dados derivados deles ainda usam os nomes antigos).
