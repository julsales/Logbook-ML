# 0009. Only training lives here; the Logbook runs the models

- Status: Accepted
- Date: 2026-11-16

## Context

Julia talked to the professor: the training must be reproducible with Docker and kept apart from the app. The two repositories are in the Logbook-Team organization.

## Decision

- This repository holds **only training**: the data, the classifier training in Python (scikit-learn, `src/enem/`), the Socratic model training (`src/socratic/`), MLflow, the dashboard, Docker Compose and the course documents. Training does not depend on the Logbook's code.
- **The Logbook implements the models.** All code the app runs stays there in Go (`internal/ml/`): classifier inference (logistic regression, KNN, decision tree or random forest, read from the JSON the training exports), packing the ENEM model for download (`enem-model-pack`), the download, question generation, the classifier features and Socratic mode. The Logbook tests that the Go inference matches scikit-learn (fixture from `src/enem/paridade.py`).
- **Evaluations of the app stay in the Logbook.** Its command line `cmd/logbook-ml` generates questions and labeling sheets, computes the features (`data/features.jsonl`) and evaluates the app's RAG and chat. It writes the results into `data/` here (JSON and CSV), and this repository only imports them into training, MLflow, the dashboard and the report (Julia approved).
- What goes where, with examples: the [Logbook's `docs/ml.md`](https://github.com/Logbook-Team/Logbook/blob/main/docs/ml.md).
