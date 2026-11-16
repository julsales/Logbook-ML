# Dashboard de ML

```bash
docker compose up --build dashboard   # da raiz do repositório; abre em http://127.0.0.1:8501
```

Sem Docker: `pip install -r requirements.txt && streamlit run app.py` (lê `../data`, ou `DATA_ROOT`).

- Abas por área (geração e rotulagem, classificador e modelo ENEM, modelo socrático, RAG, desempenho local) com gráficos das metas de `docs/specs/ml-track.md`, e uma aba **Planilhas** para ver, filtrar e baixar `labelled.jsonl`, as planilhas dos anotadores, a planilha cega do socrático e outras.
- Lê os relatórios de `data/` (última execução) ou de uma rodada congelada em `data/evals/`.
- Cores e fontes do design do Logbook (teal, argila, roxo e ocre; Newsreader nos títulos, Hanken Grotesk no texto). A ordem das cores dos gráficos foi validada para daltonismo e contraste.
- Enquanto não houver relatórios reais, a origem "Exemplo (dados fictícios)" usa `sample/`, gerada por `make_sample.py`. Tudo que vem de lá tem o aviso DADOS DE EXEMPLO e a marca EXEMPLO em cada gráfico.

Dois comandos só imprimem o resultado; salve com `-json` para o dashboard ler:

```bash
go run ./cmd/logbook-ml derive-report -json > ../Logbook-ML/data/derive-report.json   # na raiz do Logbook
go run ./cmd/logbook-ml label-agreement -json -a ... -b ... > ../Logbook-ML/data/label-agreement.json
```

`metrics.py` lê os relatórios e define meta e situação de cada métrica (sem dependências, testado em `test_metrics.py`); `app.py` só desenha. Ao mudar o formato de um relatório, ajuste `metrics.py`, `make_sample.py` e os testes. Testes: `python3 -m unittest`.
