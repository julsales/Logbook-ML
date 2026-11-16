# 0005. Course specification for the ML project

- Status: Accepted
- Date: 2026-11-11

## Context

Migrated from `docs/decisoes.md` on 2026-11-16, when decisions moved to ADRs ([0011](0011-record-decisions-as-adrs.md)). Earlier wording is in the git history of the Logbook's `CONTEXT.md` and of `docs/decisoes.md`.

## Decision

- The course's official ML project specification sets what is graded; it is summarised, with the gap analysis, in [`requisitos.md`](../requisitos.md). Where it differs from the group's proposal, the course specification wins.
- In scope: an EDA notebook over the bootstrap dataset (ENEM questions plus the labelled derived questions), at least five interpreted visualisations, holdout + k-fold + Leave-One-Out when applicable, documented hyperparameter search, a baseline plus at least three of KNN, Decision Tree, Random Forest, AdaBoost and MLP, separate MLflow experiments, Apache Airflow, an inference API, one Docker Compose that starts everything, a dashboard that reads the API, and the report in the SBC template.
- The required comparison (a baseline and three models from the list) is done with the ENEM classifier. The Socratic model is a fine-tuned language model, not one of the listed models; it counts as an extra model only if the professor accepts it.
- No embedded system and no MQTT (Julia): nothing would publish to a broker, the MQTT protocol targets small devices on poor networks, and the app speaks HTTP. New data reaches the pipeline through the inference API and is stored in a database. The report justifies this.
- The repository follows the course's suggested layout (Julia): `data/`, `notebooks/`, `src/` (`enem/`, `socratic/`, `mlflow/`), `dags/`, `api/`, `app/` (dashboard), `mlruns/` (MLflow store, outside git), `reports/`, `requirements.txt`. Until 2026-11-16 it lived under `ml/` in the Logbook.
