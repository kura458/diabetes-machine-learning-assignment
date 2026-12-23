# Diabetes Prediction Using Machine Learning

## Project Overview

This educational project uses the HBiostat diabetes dataset to study two machine-learning tasks: predicting continuous glycosylated haemoglobin (GlyHb) values through regression and predicting an assignment-defined GlyHb-threshold class through classification.

**Important:** The classification label is derived from GlyHb using the assignment threshold. It is not an independently confirmed diabetes diagnosis and must not be interpreted as one.

The repository preserves the original assignment experiments and adds a separate modular, reproducible workflow.

## Research Questions

1. How accurately can machine-learning regression models predict GlyHb levels?
2. How well can classification models distinguish observations above and at/below the assignment-defined GlyHb threshold without using GlyHb as an input?
3. Which input features contribute most to model predictions?

## Dataset

- **Source:** [HBiostat Diabetes Dataset](https://hbiostat.org/data/repo/diabetes.csv)
- **Original observations:** 403
- **Original variables:** 19
- **Observations after cleaning:** 390
- **Predictor variables:** 15

### Data Preparation

- Inspected dataset structure, data types, and missing values.
- Removed observations with missing GlyHb values.
- Removed `bp.2s` and `bp.2d` because of extensive missing data.
- Removed the `id` identifier column.
- Applied median imputation and standardization to numerical variables.
- Applied most-frequent imputation and one-hot encoding to categorical variables in the modular workflow.
- Used an 80:20 train/test split with random state 42.

## Original Assignment Experiments

The original `DATA_Exploration.py` experiment evaluated multiple regression and classification algorithms, cross-validation, and hyperparameter tuning.

### Question 1: Regression

The task predicts continuous GlyHb values.

Models evaluated included Linear Regression, Lasso, Ridge, ElasticNet, K-Nearest Neighbors, Decision Tree, Random Forest, XGBoost, CatBoost, AdaBoost, Gradient Boosting, and Support Vector Regression.

**Previously recorded original test results:**

| Model | MAE | RMSE | R-squared |
|---|---:|---:|---:|
| Random Forest | 1.0086 | 1.7615 | 0.5347 |
| CatBoost | 1.0038 | 1.7631 | 0.5338 |

Random Forest achieved the best RMSE and R-squared, while CatBoost achieved the lowest MAE.

### Question 2: Classification

The original assignment defines the binary target as:

- GlyHb > 7.0: above-threshold class (1)
- GlyHb <= 7.0: at-or-below-threshold class (0)

GlyHb is excluded from the input predictors to prevent target leakage.

Models evaluated included Logistic Regression, KNN, Decision Tree, Random Forest, SVM, Gradient Boosting, AdaBoost, XGBoost, CatBoost, and Gaussian Naive Bayes.

**Previously recorded original CatBoost test results:**

| Metric | Result |
|---|---:|
| Accuracy | 0.8974 |
| Precision | 0.6111 |
| Recall | 0.9167 |
| F1-score | 0.7333 |
| ROC-AUC | 0.9444 |

Original confusion matrix:

| | Predicted at/below threshold | Predicted above threshold |
|---|---:|---:|
| Actual at/below threshold | 59 | 7 |
| Actual above threshold | 1 | 11 |

## Additional Modular Workflow Results

The modular workflow in `src/diabetes_ml/` is a separate, reproducible implementation. Its results below come from a separate run and must not be confused with the original assignment experiment results above.

### Held-out test results

| Task | Model | MAE | RMSE | R-squared | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Regression | Random Forest | 1.0086 | 1.7615 | 0.5347 | — | — | — | — | — |
| Classification | CatBoost | — | — | — | 0.8718 | 0.6000 | 0.5000 | 0.5455 | 0.9242 |

Modular classification confusion matrix:

| | Predicted class 0 | Predicted class 1 |
|---|---:|---:|
| Actual class 0 | 62 | 4 |
| Actual class 1 | 6 | 6 |

### Five-fold cross-validation

Cross-validation is performed on the training split within the modular workflow. Values below are mean and standard deviation across folds.

| Task | Metric | Mean | Standard deviation |
|---|---|---:|---:|
| Regression | MAE | 0.9638 | 0.1529 |
| Regression | RMSE | 1.4585 | 0.2644 |
| Regression | R-squared | 0.5043 | 0.1691 |
| Classification | Accuracy | 0.9263 | 0.0127 |
| Classification | Precision | 0.8319 | 0.1087 |
| Classification | Recall | 0.6911 | 0.1198 |
| Classification | F1 | 0.7390 | 0.0529 |
| Classification | ROC-AUC | 0.9230 | 0.0355 |

The held-out test metrics and cross-validation averages measure different evaluation procedures; they should not be compared as if they were the same split.

A machine-readable comparison of the previously recorded original and modular held-out results is available in [`reports/model_comparison.csv`](reports/model_comparison.csv). The expanded long-format evaluation table, including modular five-fold CV means and standard deviations, is in [`reports/evaluation_summary.csv`](reports/evaluation_summary.csv). The workflows are kept separate because they are distinct experiment runs.

## Feature Importance

Feature-importance outputs are generated for both modular models. The original experiment identified `stab.glu` as an influential predictor. Feature importance is model-dependent predictive information; it does not establish causation.

## Cross-Validation and Optimization

The original assignment includes five-fold cross-validation and RandomizedSearchCV comparisons for Random Forest regression and CatBoost classification. The original tuned models did not improve their corresponding reported held-out test results. The modular workflow performs its own training-split cross-validation and is not a replacement for the original experiment.

## Project Structure

```text
Diabetes_Assignment/
|-- .github/workflows/python-tests.yml
|-- DATA_Exploration.py
|-- DATA_Eploration.py (supplementary assignment file)
|-- Practiceone.ipynb
|-- notebooks/ (three focused phase notebooks)
|-- practiceone.py
|-- Q1_Regression_Feature_Importance.png
|-- Q2_CatBoost_Confusion_Matrix.png
|-- Q2_Classification_Feature_Importance.png
|-- Q3_Confusion_Matrix.png
|-- diabetes.csv
|-- figures/
|-- reports/
|   |-- final_report.md
|   |-- model_comparison.csv
|   |-- evaluation_summary.csv
|   `-- generate_visualizations.py
|-- src/diabetes_ml/
|   |-- config.py
|   |-- data.py
|   |-- evaluation.py
|   |-- pipeline.py
|   `-- __init__.py
|-- tests/test_core.py
|-- artifacts/
|   |-- run_metadata.json
|   `-- results/
|-- MACHINE LEARNINGreport.docx
|-- requirements.txt
|-- README.md
`-- .gitignore
```

The supplementary notebook and scripts are retained as assignment materials; the maintained modular implementation is under `src/diabetes_ml/`.

Generated serialized model files are saved under `artifacts/models/` locally and are ignored by Git. Recreate them by running the modular workflow; they are not required to run the tests. The GitHub Actions workflow also trains the models, generates four evaluation/feature-importance plots, and publishes models, CSV results, metadata, and plots as a downloadable workflow artifact named `diabetes-ml-models-and-results` (30-day retention).

## Installation

From the repository root:

```bash
python -m pip install -r requirements.txt
```

## Execution

Run the original assignment:

```bash
python DATA_Exploration.py
```

Run the modular workflow:

```bash
python -m unittest discover -s tests -v
python -m src.diabetes_ml.pipeline
```

The modular runner writes model metrics, five-fold cross-validation summaries, confusion matrix, feature-importance CSV files, serialized models, and run metadata under `artifacts/`. Run `python reports/generate_visualizations.py` after training to generate CV and feature-importance plots under `figures/generated/`. GitHub Actions runs the unit tests, trains the models, generates plots, and uploads the outputs as a downloadable artifact.

## Limitations

- The dataset contains a relatively small number of observations.
- The classification target is an assignment-defined GlyHb threshold, not an independently confirmed medical diagnosis.
- Model performance on this dataset does not establish clinical suitability.
- Predictive feature importance does not establish causal relationships.
- External validation would be required before any real-world clinical use.

## Author

**Kura Lemma**  
Software Engineering  
Debre Berhan University

## Dataset Reference

HBiostat. Diabetes dataset.  
https://hbiostat.org/data/repo/diabetes.csv

See [the final technical report](reports/final_report.md) for methodology, results, limitations, and reproducibility details.
