# Dashboard

`docker compose up --build` e abra http://localhost:8501. O repositório inteiro é montado só para leitura em `/data`.

Sem Docker: `pip install -r requirements.txt && DATA_ROOT=.. streamlit run app.py`.

- Abas por área (geração e rotulagem, classificador e modelo ENEM, modelo socrático, RAG, desempenho local) com gráficos das metas da spec, e uma aba **Planilhas** para ver, filtrar e baixar `labelled.jsonl`, as planilhas dos anotadores, a planilha cega do socrático e outras.
- Cores e fontes do design do Logbook (teal, argila, roxo e ocre; Newsreader nos títulos, Hanken Grotesk no texto). A ordem das cores dos gráficos foi validada para daltonismo e contraste.
- Enquanto não houver relatórios reais, a origem "Exemplo (dados fictícios)" usa `sample/`, gerada por `make_sample.py`. Tudo que vem de lá tem o aviso DADOS DE EXEMPLO e a marca EXEMPLO em cada gráfico.

`metrics.py` lê os relatórios e define meta e situação de cada métrica (sem dependências, testado em `test_metrics.py`); `app.py` só desenha. Ao mudar o formato de um relatório no Logbook, ajuste `metrics.py`, `make_sample.py` e os testes.
