# 0017. The classifier compares six families against an area and batch prior

- Status: Accepted
- Date: 2026-11-24

## Context

The first spec listed Logistic Regression, KNN, Decision Tree and Random Forest, with the features limited to the submodel's embeddings. Training on silver labels showed that embedding-only features carry little signal and that a model can score a good ROC-AUC just by knowing the area and the generation batch: an independent review found that a lookup table of area and batch, with no text, reaches test ROC-AUC 0.755 against 0.77 for the model. Julia asked (2026-11-24) to add XGBoost and LightGBM, and the review asked for that prior to be a baseline and for the 2024 test to stay out of the decisions.

## Decision

- **Families.** The comparison covers, in this order: majority class, the similarity rule, Logistic Regression, KNN, Decision Tree, Random Forest, **LightGBM** and **XGBoost**. Hyperparameters come from a grid searched inside nested cross-validation on the development editions.
- **Features.** 8 embedding features plus 34 lexical features of the question text (`src/enem/atributos_lexicais.py`: command form, alternative lengths and overlap, support of the answer in the base text, area). No feature may come from the judge or from a model that produces the label.
- **Selection by development only.** The family is picked by the mean F1 of the invalid class in grouped 5-fold cross-validation on the development editions; the threshold comes from development out-of-fold scores. The 2024 test set is read to report, never to choose a family, a feature, a threshold or a prompt. Silver numbers from earlier iterations did consult it, so they stay exploratory; the final run on human labels reads it once.
- **Area and batch prior.** Every run reports a baseline that only knows the invalid rate of each (area, batch) pair, with its CV and test ROC-AUC. The report flags `noSignalBeyondPrior` when the model's CV ROC-AUC is not at least 0.03 above that baseline.
- **Per batch.** The evaluation reports each batch separately, because batches from different generators have different invalid rates.
- **Export.** Boosted trees are exported as plain JSON (leaf values, float32 thresholds, sigmoid) so the Go app can run them without a Python runtime. A parity test compares the exported model with the library.

## Consequences

- The reported ROC-AUC can no longer hide a model that only learned the composition of the batches.
- LightGBM and XGBoost add two dependencies to the training image; they are not needed by the app.
- With 589 development items the boosted models did not beat Logistic Regression; they stay in the comparison and may win with the human labels.
