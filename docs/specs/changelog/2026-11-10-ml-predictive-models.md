# 2026-11-10 — ML features become downloadable predictive models

The ML-track features were spread over Settings → Workspace (dataset import), the note's Quiz and Flashcards tabs, and the review screen, with nothing marking them as ML, and their code sat among the core packages. The maintainer asked for them to be clearly separated in the code and in the app, and clarified that what the user downloads is the predictive model itself, never a dataset: the app carries no ENEM data.

- App: Settings → AI and Chat → "Predictive models" lists the ENEM model with the download icon and an "ML" badge. It is one file with the questao_valida classifier and the ENEM questions it checks against, pinned by SHA-256. Until it is downloaded, nothing ENEM appears; afterwards each ENEM surface carries the badge. The Socratic model follows in a separate change and turns on Socratic mode.
- Evaluation: `logbook-ml enem-eval` reports what a student would be served with and without the classifier; `enem-model-pack` builds the published file.
- Code: `internal/ml/{enem,enemmodel,enemstudy,derived,labeling,validity,rageval,studystats}`, `app_ml.go`, `frontend/src/ml/`. The classifier is no longer embedded in the build (`internal/ml/validity/model` and `validity.Shipped` are gone), and the folder-picker import is removed.
