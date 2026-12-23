# Diabetes Machine Learning — Final Technical Report

## 1. Objective
This educational project studies two tasks using the HBiostat diabetes dataset: predicting continuous glycosylated haemoglobin (GlyHb) with regression and classifying an assignment-defined elevated-GlyHb label. The classification output is not a clinical diagnosis.

## 2. Dataset and preparation
The source dataset contains 403 observations and 19 columns. The documented cleaning process removes 13 rows with missing GlyHb, drops the identifier `id`, and removes `bp.2s` and `bp.2d` because of extensive missingness. This leaves 390 observations and 15 predictors. Numeric missing values are median-imputed and scaled; categorical missing values are most-frequent-imputed and one-hot encoded. The split is 80:20 with random state 42. Preprocessing is fitted within model pipelines to reduce leakage.

## 3. Research questions
1. How accurately can the selected regression models predict GlyHb?
2. How well can the selected classifier identify observations above the assignment threshold without using GlyHb as an input?
3. Which input features contribute most to model predictions?

## 4. Previously recorded experimental results
The assignment's existing experiment recorded Random Forest regression MAE 1.0086, RMSE 1.7615, and R² 0.5347. CatBoost regression recorded MAE 1.0038, RMSE 1.7631, and R² 0.5338. For classification using GlyHb > 7.0, the recorded CatBoost results were accuracy 0.8974, precision 0.6111, recall 0.9167, F1 0.7333, and ROC-AUC 0.9444. These are the original assignment results, not outputs guaranteed by the new modular runner.

## 5. Cross-validation and tuning
The original assignment includes five-fold cross-validation and RandomizedSearchCV comparisons for Random Forest regression and CatBoost classification. The tuned models did not improve the corresponding reported held-out test results, so the original models were retained. See the notebook/script outputs and submitted Word report for full experiment detail.

## 6. Interpretation
Stabilized glucose (`stab.glu`) was the strongest reported predictor in both tasks. Feature importance represents model-dependent predictive association; it does not establish causation or the direction of a clinical effect.

## 7. Limitations
- The dataset is small and may not represent other populations.
- The classification label is an assignment-defined GlyHb threshold, not independently confirmed diabetes status.
- Classification metrics depend on the chosen threshold and class balance.
- Feature importance is not causal evidence.
- External validation is required before any real-world clinical use.

## 8. Reproducibility and generated artifacts
Run `python -m src.diabetes_ml.pipeline` to train the modular Random Forest regression and CatBoost classification pipelines. The runner writes serialized models to `artifacts/models/`, held-out metrics, five-fold training-only cross-validation summaries, confusion matrix, and regression/classification feature-importance CSV files to `artifacts/results/`, and run metadata to `artifacts/run_metadata.json`. Unit tests cover cleaning, target leakage prevention, preprocessing construction, and evaluation metrics; GitHub Actions runs them automatically. Run tests with `python -m unittest discover -s tests -v`.

## 9. Future work
Consider repeated/nested cross-validation, threshold analysis, calibration, SHAP or partial-dependence analysis, and validation on an independent dataset.
