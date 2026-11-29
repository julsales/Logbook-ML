"""DAG de treino do classificador questao_valida: treina, registra e leva a Staging.

Começa em data/features.jsonl (o `classify-features` do Logbook, com rótulos humanos). O treino
(src/enem/train.sh) registra a rodada no MLflow; depois a DAG registra o modelo no Registry e tenta
promover a Staging, só se passar na regra. Production continua sendo decisão de uma pessoa
(`python3 src/mlflow/registry.py promover enem <versão> Production`).
"""

import os
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator

REPO = os.environ.get("LOGBOOK_ML_REPO", str(Path(__file__).resolve().parents[1]))

with DAG(
    dag_id="treino_enem",
    description="Treina o classificador do modelo ENEM, registra no MLflow e tenta Staging",
    start_date=datetime(2026, 11, 1),
    schedule=None,  # manual: o treino só faz sentido quando há rótulos novos
    catchup=False,
    max_active_runs=1,
    tags=["logbook-ml", "treino"],
) as dag:
    verificar_features = BashOperator(
        task_id="verificar_features",
        bash_command=f'test -s "{REPO}/data/features.jsonl" || '
                     f'(echo "falta data/features.jsonl (Logbook: classify-features)" >&2; exit 1)',
    )
    treinar = BashOperator(task_id="treinar", bash_command=f'cd "{REPO}" && src/enem/train.sh')
    registrar = BashOperator(
        task_id="registrar",
        bash_command=f'cd "{REPO}" && python3 src/mlflow/registry.py registrar enem',
        do_xcom_push=True,  # a última linha: "<modelo> versão N (rodada R)"
    )
    staging = BashOperator(
        task_id="staging",
        bash_command=(f'cd "{REPO}" && V=$(echo "{{{{ ti.xcom_pull(task_ids=\'registrar\') }}}}" '
                      "| sed -n 's/.* \\([0-9][0-9]*\\) (rodada.*/\\1/p') && "
                      'python3 src/mlflow/registry.py promover enem "$V" Staging || echo "não promovido a Staging"'),
    )
    verificar_features >> treinar >> registrar >> staging
