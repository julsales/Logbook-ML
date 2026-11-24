"""DAG de inferência: pega as questões novas (atributos) e chama a API.

Entrada em data/inference/inbox/*.jsonl, saída em data/inference/results/. A API grava cada
inferência (GET /predictions) e o dashboard lê de lá. A API usa o modelo em Production do Registry.
"""

import os
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

import inferir

REPO = Path(os.environ.get("LOGBOOK_ML_REPO", Path(__file__).resolve().parents[1]))
API = os.environ.get("LOGBOOK_API_URL", "http://api:8000")
CAIXA = REPO / "data" / "inference" / "inbox"
SAIDA = REPO / "data" / "inference" / "results"


def inferir_caixa():
    resumo = inferir.processar(CAIXA, SAIDA, API)
    for arquivo, (ok, erros) in resumo.items():
        print(f"{arquivo}: {ok} inferências, {erros} erros")
    if any(erros for _, erros in resumo.values()):
        raise RuntimeError(f"houve erros de inferência: {resumo}")


with DAG(
    dag_id="inferencia_enem",
    description="Atributos novos -> API de inferência -> data/inference/results",
    start_date=datetime(2026, 11, 1),
    schedule="@hourly",
    catchup=False,
    max_active_runs=1,
    tags=["logbook-ml", "inferencia"],
) as dag:
    api_no_ar = BashOperator(task_id="api_no_ar", bash_command=f"curl -fsS {API}/health")
    inferir_novas = PythonOperator(task_id="inferir_novas", python_callable=inferir_caixa)
    api_no_ar >> inferir_novas
