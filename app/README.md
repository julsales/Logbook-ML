# Dashboard de ML

```bash
docker compose up --build dashboard   # da raiz do repositório; abre em http://127.0.0.1:8501
```

Sem Docker: `pip install -r requirements.txt && streamlit run app.py` (lê `../data`, ou `DATA_ROOT`).

No Streamlit Community Cloud, use o arquivo principal `app/app.py`, a branch `main` e Python 3.12; as dependências do dashboard estão em `app/requirements.txt`. O snapshot da última execução fica versionado em `data/`, então o app público abre com dados. A API e o MLflow não existem nesse ambiente e aparecem como fora do ar na aba Produção.

- Quatro abas, cada uma abrindo com a pergunta que responde:
  - **Dados**: de onde vêm as questões e o que o juiz rejeitou (os lotes de `data/input/` com o nome legível do `lote.json`, tamanho e origem de cada um; questões inválidas por área, comando × alternativas e critérios reprovados somando todos os lotes, sem pôr um lote contra outro; a regra que define uma questão inválida; rotulagem humana).
  - **Treino**: como o modelo foi escolhido (baselines × modelos, busca de hiperparâmetros, modelo escolhido e registro).
  - **Ganho**: se o modelo ajuda (com e sem o modelo e Best-of-N contra sorteio de `filtro-eval.json`, com o ganho em pontos percentuais no topo).
  - **Produção**: o que está rodando agora (execução atual do pipeline, passos de `pipeline-status.json` e `pipeline-run.json`, serviços e inferências da API).
- Depois delas, **Juízes**, **Modelo socrático**, **RAG**, **Desempenho local** e **Planilhas** (ver, filtrar e baixar `labelled.jsonl`, as planilhas dos anotadores, a planilha cega do socrático e outras) só aparecem quando os arquivos delas existem e não estão vazios.
- Cada aba abre com um parágrafo curto e cada gráfico, tabela ou cartão importante tem um "O que é isto?" com o que o número é, de onde vem e como ler. Os textos ficam em `glossario.py` (chave → `titulo`, `o_que_e`, `como_ler`); `test_glossario.py` confere que toda chave usada em `app.py` existe.
- Os cartões das metas de `docs/specs/ml-track.md` ficam na seção **Metas**, no fim da página; a tabela de metas de cada parte fica no fim da aba dela.
- Lê os relatórios de `data/` (última execução) ou de uma rodada congelada em `data/evals/`.
- Cores e fontes do design do Logbook (teal, argila, roxo e ocre; Newsreader nos títulos, Hanken Grotesk no texto). A ordem das cores dos gráficos foi validada para daltonismo e contraste.

O comando de concordância imprime o relatório em JSON para o dashboard ler (salve em `data/`; `data/derive-report.json` é o resumo estático das gerações descrito em `docs/README.md`):

```bash
python3 src/geracao/rotulagem.py concordancia --json -a <sheet-a.csv> -b <sheet-b.csv> > data/label-agreement.json
```

`metrics.py` lê os relatórios e define meta e situação de cada métrica (sem dependências, testado em `test_metrics.py`); `app.py` só desenha. Ao mudar o formato de um relatório, ajuste `metrics.py` e os testes. Testes: `python3 -m unittest`.
