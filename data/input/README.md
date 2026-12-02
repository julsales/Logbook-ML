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
| `features.jsonl` | não | cache dos 8 atributos de embedding por `itemId` (com `textSha`, a marca do texto). **Todo lote novo deve vir com ele completo**: o treino só o lê. O pipeline completa sozinho os itens que faltam, e só esses chamam o Ollama |
| `lote.json` | não | nome legível e descrição do lote para o dashboard: `nome`, `descricao`, `gerador`, `modelo`, `filtro_previo`, `juiz` (todos opcionais). O pipeline ignora este arquivo; sem ele, o dashboard usa o nome da pasta |

Regras:

- Rótulos **silver** (veredito de LLM) e **humanos** não se misturam na mesma execução: o pipeline para com um aviso. Silver só testa o pipeline (ADR 0015).
- Para usar outra pasta sem mexer nesta: `INPUT_DIR=data/meus-lotes docker compose up --build`.
- **Quem é inválida.** Se a linha traz os cinco campos do juiz, o pipeline aplica a regra `completa` a eles (ADR 0019): válida só se os quatro critérios (`consistente_gabarito`, `mesmo_conteudo`, `independente`, `resposta_unica`), o comando completo (`judgeCommandAgrees`) e a habilidade da área (`judgeKeepsArea`) valem, o texto-base não foi copiado (`judgeCopiedText` falso) e a nota de qualidade é 2 ou 3. Sem esses campos, vale o `questaoValida` da linha. Nesse caso, `questaoValida` é ignorado: depois de mudar os campos do juiz (ou `judgements.jsonl`), rode `python3 src/enem/juiz.py reaplicar data/input/<lote>` para manter `questaoValida` igual, sem chamar nenhuma API. O estado da execução (`regraDoRotulo`) e o painel dizem qual regra foi usada.
- Para re-rotular um item sem campos do juiz, edite `questaoValida` e rode de novo; nada é recalculado nos atributos de embedding.
- Itens sem atributos no `features.jsonl` precisam do Ollama com `nomic-embed-text`, que **não sobe por padrão**. Com Docker: `docker compose --profile embeddings run --rm ollama-modelo` e depois `docker compose run --rm pipeline`; sem Docker: `ollama serve`, `ollama pull nomic-embed-text` e `OLLAMA_HOST` se não for o endereço padrão. Se o Ollama não estiver no ar, o pipeline para antes de treinar e diz quantos itens faltam. Os dois lotes deste repositório já estão completos.
- `python3 src/enem/embeddings.py verificar data/input/<lote>` recalcula 5 itens e compara com os atributos que o `classify-features` do Logbook gravou no `features.jsonl` do lote.

Os lotes que vêm no repositório (`go-sem-filtro` e `python-filtrado`) têm rótulos silver do juiz `tencent/hy4-flash` (veja `data/silver/README.md`). Pela regra completa, 38 das 438 questões do `go-sem-filtro` e 276 das 363 do `python-filtrado` são válidas.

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
| Juiz | juiz de IA `tencent/hy4-flash`, regra "completa" (os quatro critérios das pessoas, comando completo, habilidade da área, sem cópia do texto-base e nota de qualidade 2 ou 3) | o mesmo juiz, a mesma regra |
| Inválidas segundo o juiz | 91% (400 de 438): humanas 93%, linguagens 99%, matemática 80%, natureza 94% (eram 38% pela regra dos quatro critérios) | 24% (87 de 363): humanas 24%, linguagens 26%, matemática 18%, natureza 28% (eram 15%) |

Os rótulos dos dois são **rótulos do juiz de IA**, provisórios até as pessoas rotularem.

A diferença na taxa de inválidas entre os lotes **não prova qual gerador é melhor**: os dois diferem em gerador, lugar onde rodaram, filtro prévio e tamanho. Por isso o dashboard não compara um lote com o outro; ele soma os dois como um conjunto só. O que ainda falta é comparar o juiz de IA com as pessoas, quando as planilhas humanas voltarem ([#56](https://github.com/Logbook-Team/Logbook-ML/issues/56)).

Os nomes das pastas dizem como cada lote foi feito; até dezembro de 2026 eles se chamavam `lote-14b-juiz` e `lote-py-juiz` (os resultados congelados em `data/evals/` e outros dados derivados deles ainda usam os nomes antigos).
