# 0010. The Socratic model evaluation lives here

- Status: Accepted
- Date: 2026-11-16

## Context

The evaluation measures the model (fine-tuned against base), not the app, so it belongs with the training and the report (Julia, 2026-11-16).

## Decision

- The Socratic model's evaluation with and without the model (RF10) runs in Python here (`src/socratic/avaliacao.py`). It calls Ollama directly with the same message the app's Socratic mode sends and is logged in MLflow with the training.
- The Logbook keeps only the tests of Socratic mode inside the app. Issue RF10 moved here (#5).
