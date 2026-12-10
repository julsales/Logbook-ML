# DAGs do Apache Airflow

| DAG | Quando roda | O que faz |
| --- | --- | --- |
| `treino_enem` | manual | O pipeline principal, uma tarefa por passo (`dados`, `atributos`, `treino`, `filtro`, `mlflow`, `registro`, `publicar`), sobre o que estiver em `data/input/`. Registra o modelo no Registry e tenta Staging. Production continua manual. |
| `inferencia_enem` | de hora em hora | Confere a API, lê `data/inference/inbox/*.jsonl` (atributos novos), chama `POST /predict` e grava em `data/inference/results/`. Os arquivos lidos vão para `inbox/processados/`. |

A lógica de `inferencia_enem` fica em `inferir.py` (só biblioteca padrão), testada sem o Airflow.

## Rodar

```bash
docker compose up --build airflow api mlflow    # Airflow em http://127.0.0.1:8080
```

O serviço roda `airflow standalone`; a senha do usuário `admin` sai nos logs (`docker compose logs airflow`) e fica em `mlruns/airflow/`. Ative as DAGs na interface e dispare `treino_enem`.

Testes: `cd dags && python3 -m unittest -v` (rodam em `src/testes.sh`).
