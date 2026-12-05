# 0022. An unchanged model keeps its Registry version, and inference waits for Production

- Status: Accepted
- Date: 2026-12-05

## Context

The one-command pipeline ([0018](0018-the-main-pipeline-runs-with-one-command-from-data-input.md)) registered a new version of `logbook-enem-validade` on every run, so each `docker compose up` with the same data added a version for the same model. Its last step sends the test items to the inference API, and the API serves the version in Production, which a person promotes. After the first promotion, a new run scored its items with the old Production model: with a different feature list every call failed with 422 and the run was shown as failed after its results were already published; with the same list, the inferences came from the old model and looked like this run's. Julia approved the fix on 2026-12-05.

## Decision

- **A version per model, not per run.** Each version is tagged `modelo_sha256` with the SHA-256 of its `validity-model.json`. Before registering, the `registro` step looks for a version with the same tag and reuses it: no new version, its stage is kept, and `pipeline-run.json` records `reutilizada: true`. A different model gets a new version, as before.
- **The API keeps serving Production.** It does not serve unpromoted models. `/reload` and `/health` also return `featureNames`, the features the served model reads.
- **Inference waits when the served model reads other features.** After `/reload`, the `inferencia` step compares the API's `featureNames` with this run's `feature-names.txt`. If they differ, the step is skipped, not failed, and records `{"pulado": true, "motivo", "modelSource", "modelVersion"}`; the run stays successful. Otherwise it scores as before and records which version scored (`modelSource`, `modelVersion`).
- **The dashboard says which model scored.** A skipped step shows as skipped with its reason, and the inference section says which version scored the last run's items or why it skipped them.

## Consequences

- Running the stack again with the same data no longer fills the Registry with copies of one model.
- Until a person promotes a model with a new feature list, the pipeline does not write inferences for it. Inferences written with the same feature list come from the Production model, and the dashboard says so.
- An API without `featureNames` (older image) is not blocked; the step runs as before.
