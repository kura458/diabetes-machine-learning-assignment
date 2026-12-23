# Diabetes Machine Learning — Final Technical Report

## 1. Objective

This educational project studies two tasks using the HBiostat diabetes dataset: predicting continuous glycosylated haemoglobin (GlyHb) with regression and classifying an assignment-defined GlyHb-threshold label. The classification output is not a clinical diagnosis.

## 2. Dataset and preparation

The source dataset contains 403 observations and 19 columns. The documented cleaning process removes 13 rows with missing GlyHb, drops the identifier `id`, and removes `bp.2s` and `bp.2d` because of extensive missingness. This leaves 390 observations and 15 predictors. Numeric missing values are median-imputed and scaled; categorical missing values are most-frequent-imputed and one-hot encoded in the modular workflow. The split is 80:20 with random state 42. Preprocessing is fitted within model pipelines to reduce leakage.

## 3. Research questions

1. How accurately can the selected regression models predict GlyHb?
2. How well can the selected classifier identify observations above the assignment threshold without using GlyHb as an input?
3. Which input features contribute most to model predictions?

## 4. Original assignment experimental results

The original assignment experiment recorded Random Forest regression MAE 1.0086, RMSE 1.7615, and R² 0.5347. CatBoost regression recorded MAE 1.0038, RMSE 1.7631, and R² 0.5338.

For classification using GlyHb > 7.0, the original CatBoost results were accuracy 0.8974, precision 0.6111, recall 0.9167, F1 0.7333, and ROC-AUC 0.9444. These results belong to the original assignment experiment.

## 5. Additional modular workflow results

The separate modular runner (`python -m src.diabetes_ml.pipeline`) produced the following held-out test results:

| Task | Model | MAE | RMSE | R² | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Regression | RandomForestRegressor | 1.0086 | 1.7615 | 0.5347 | — | — | — | — | — |
| Classification | CatBoostClassifier | — | — | — | 0.8718 | 0.6000 | 0.5000 | 0.5455 | 0.9242 |

The modular classification confusion matrix was:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 62 | 4 |
| Actual 1 | 6 | 6 |

The modular runner's classification results differ from the original experiment. They are reported separately because they come from a separate implementation/run; they must not replace or be presented as the original assignment results.

## 6. Modular five-fold cross-validation

The modular workflow performs five-fold cross-validation on the training split. The reported values are fold means and standard deviations:

| Task | Metric | Mean | Standard deviation |
|---|---|---:|---:|
| Regression | MAE | 0.9638 | 0.1529 |
| Regression | RMSE | 1.4585 | 0.2644 |
| Regression | R² | 0.5043 | 0.1691 |
| Classification | Accuracy | 0.9263 | 0.0127 |
| Classification | Precision | 0.8319 | 0.1087 |
| Classification | Recall | 0.6911 | 0.1198 |
| Classification | F1 | 0.7390 | 0.0529 |
| Classification | ROC-AUC | 0.9230 | 0.0355 |

Cross-validation means and held-out test metrics are different evaluation summaries and should not be treated as measurements on the same data.

## 7. Original cross-validation and tuning

The original assignment includes five-fold cross-validation and RandomizedSearchCV comparisons for Random Forest regression and CatBoost classification. The tuned models did not improve the corresponding reported held-out test results, so the original models were retained. See the original script/notebook and submitted Word report for the full experiment detail.

## 8. Interpretation

Stabilized glucose (`stab.glu`) was identified as an influential predictor in the original experiments. Feature importance represents model-dependent predictive association; it does not establish causation or the direction of a clinical effect.

## 9. Limitations

- The dataset is small and may not represent other populations.
- The classification label is an assignment-defined GlyHb threshold, not independently confirmed diabetes status.
- Classification metrics depend on the chosen threshold and class balance.
- Feature importance is not causal evidence.
- External validation is required before any real-world clinical use.

## 10. Reproducibility and generated artifacts

Install dependencies with `python -m pip install -r requirements.txt`. Run unit tests with `python -m unittest discover -s tests -v`, then execute the modular workflow with `python -m src.diabetes_ml.pipeline`.

The runner writes serialized models to `artifacts/models/`, held-out metrics, five-fold training-only cross-validation summaries, confusion matrix, and regression/classification feature-importance CSV files to `artifacts/results/`, and run metadata to `artifacts/run_metadata.json`. Unit tests cover cleaning, target leakage prevention, preprocessing construction, and evaluation metrics. GitHub Actions runs the unit tests automatically.

