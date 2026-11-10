# Dashboard

`docker compose up --build` e abra http://localhost:8501. O repositório inteiro é montado só para leitura em `/data`.

Sem Docker: `pip install -r requirements.txt && DATA_ROOT=.. streamlit run app.py`.

`metrics.py` lê os relatórios e define meta e situação de cada métrica (sem dependências, testado em `test_metrics.py`); `app.py` só desenha. Ao mudar o formato de um relatório no Logbook, ajuste `metrics.py` e os testes.
