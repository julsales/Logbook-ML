"""Configuração do MLflow da trilha de ML, igual em todos os scripts.

Como na atividade de versionamento da disciplina, o MLflow roda local, com o
banco em SQLite: mlruns/mlflow.db (fora do git). Os artefatos
ficam em mlruns/artifacts. Mude com MLFLOW_TRACKING_URI.
"""

import os
from pathlib import Path

ML = Path(__file__).resolve().parents[2]
EXPERIMENTS = ML / "data"  # data: relatórios, planilhas e releases
STORE = ML / "mlruns"

# Nomes dos dois modelos no Model Registry.
ENEM_MODEL = "logbook-enem-validade"
SOCRATIC_MODEL = "logbook-socratico"


def tracking_uri():
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{STORE / 'mlflow.db'}")


def setup(experiment=None):
    """Aponta o MLflow para o banco da trilha e escolhe o experimento."""
    import mlflow

    STORE.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri())
    if experiment:
        if mlflow.get_experiment_by_name(experiment) is None:
            artifacts = None
            if tracking_uri().startswith("sqlite:"):
                artifacts = (STORE / "artifacts").as_uri()
            mlflow.create_experiment(experiment, artifact_location=artifacts and f"{artifacts}/{experiment}")
        mlflow.set_experiment(experiment)
    return mlflow
