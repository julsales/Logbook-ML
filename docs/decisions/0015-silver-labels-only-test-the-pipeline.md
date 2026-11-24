# 0015. Silver labels only test the pipeline

- Status: Accepted
- Date: 2026-11-23

## Context

The classifiers need labels from two human raters, blind to each other (see [0005](0005-course-specification-for-the-ml-project.md)). Until those sheets are filled, nothing has been trained, so the pipeline (features, training, MLflow, export, evaluation) has never run end to end on the real derived questions. The generation step already produces a verdict per item from an external verifier (`deepseek/deepseek-v4.1-flash-1017`, see [0007](0007-derived-questions-are-sibling-items-generated-with-qwen3-14b.md)). Julia approved using those verdicts as provisional labels to test the pipeline.

## Decision

- Verifier verdicts used as labels are called **silver** labels. They live in their own folder (`data/silver/<batch>/`), never in `data/labeling/` or in `labelled.jsonl`, and every row carries `labelSource: "silver"`.
- `src/enem/silver.py` builds them; `src/enem/treino.py --label-source silver` trains on them. The report and the evaluation then carry `labelSource: "silver"` and `finalResult: false`, and the MLflow run gets the tag `label_source=silver`.
- A silver model imitates the verifier, not the raters. It is never reported as a project result, never promoted to Production in the Model Registry, and never mixed with human labels in the final training.
- Labels from the final training come only from the two human raters, never from a language model.

## Consequences

- The pipeline and the with/without-model evaluation can be exercised and made reproducible before the human labels exist.
- Numbers from silver runs are only comparable with each other.
- The same commands run again, unchanged apart from the flag, with the human-labelled features.
