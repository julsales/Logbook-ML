"""DAG do pipeline de treino: os mesmos passos do `docker compose up`, uma tarefa por passo.

Cada tarefa roda `python3 src/pipeline/run.py --passo X` com a mesma rodada (a data da execução do
Airflow), então os dados de data/input/ viram atributos, treino, avaliação, rodadas no MLflow e uma versão
no Model Registry, em Staging se passar na regra. Production continua sendo decisão de uma pessoa
(`python3 src/mlflow/registry.py promover enem <versão> Production`).

Para treinar com dados novos: troque o que está em data/input/ e dispare a DAG (ou rode `docker compose up`
de novo). Os atributos de embedding já vêm no lote; só itens sem eles chamam o Ollama (perfil `embeddings` do Compose).
"""

import os
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator

REPO = os.environ.get("LOGBOOK_ML_REPO", str(Path(__file__).resolve().parents[1]))
PASSOS = ("dados", "atributos", "treino", "filtro", "mlflow", "registro", "publicar")

with DAG(
    dag_id="treino_enem",
    description="Pipeline do classificador do modelo ENEM: dados, atributos, treino, avaliação, MLflow e registro",
    start_date=datetime(2026, 11, 1),
    schedule=None,  # manual: o treino só faz sentido quando os dados de data/input/ mudam
    catchup=False,
    max_active_runs=1,
    tags=["logbook-ml", "treino"],
) as dag:
    tarefas = [
        BashOperator(
            task_id=passo,
            bash_command=f'cd "{REPO}" && python3 src/pipeline/run.py --passo {passo} --rodada "{{{{ ts_nodash }}}}"',
        )
        for passo in PASSOS
    ]
    for anterior, seguinte in zip(tarefas, tarefas[1:]):
        anterior >> seguinte
