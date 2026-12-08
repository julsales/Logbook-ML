# 0023. SQLite is the database, with no Postgres service

- Status: Accepted
- Date: 2026-12-08

## Context

The course specification lists a database among the Docker Compose services, next to MLflow, Airflow, the API and the dashboard. Everything in this repository stores its data in SQLite today: the inferences the API writes (`api/service.py`), the MLflow store (`mlruns/mlflow.db`) and the app's workspace. The volume is small, on the order of hundreds of inferences. The decision was taken by Julia, on the question of whether Postgres would be worth one more service.

## Decision

- SQLite stays as the database. There is no Postgres service in `docker-compose.yml`.
- The justification goes into the final report and into the README: the data volume is small, one fewer service keeps the single `docker compose up --build` lighter, and the connection is a single path or URL that can be swapped later.

## Consequences

- The course check that looks for a database service marks this item. The report must justify it (this ADR is the source).
- Moving to Postgres later means changing the store in `api/service.py` and the MLflow backend URI in `docker-compose.yml`, plus a new service. Nothing else in the design depends on SQLite.
