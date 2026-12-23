# Diabetes Prediction Using Machine Learning

## Project Overview

This project applies machine learning techniques to analyze diabetes-related clinical data and develop predictive models for regression and classification tasks.

The project uses the Pima Indians diabetes-related dataset available from the HBiostat data repository.

## Research Questions

1. How accurately can machine learning regression models predict glycosylated hemoglobin (GlyHb) levels?
2. How effectively can machine learning classification models classify observations into diabetic and non-diabetic categories using the selected GlyHb threshold?

## Dataset

- **Source:** [HBiostat Diabetes Dataset](https://hbiostat.org/data/repo/diabetes.csv)
- **Original observations:** 403
- **Original variables:** 19
- **Observations after cleaning:** 390
- **Predictor variables:** 15

### Data Preparation

The following preparation activities were performed:

- Inspected dataset structure, data types, and missing values.
- Removed observations with missing GlyHb values.
- Removed `bp.2s` and `bp.2d` because of extensive missing data.
- Removed the `id` column because it is an identifier rather than a useful predictor.
- Applied median imputation and standardization to numerical variables.
- Applied most-frequent imputation and one-hot encoding to categorical variables.
- Used an 80:20 training and testing split with random state 42.

## Machine Learning Tasks

### Question 1: Regression

The regression task predicts GlyHb levels.

Models evaluated include:

- Linear Regression
- Lasso Regression
- Ridge Regression
- ElasticNet
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- XGBoost
- CatBoost
- AdaBoost
- Gradient Boosting
- Support Vector Regression

**Best test results:**

| Model | MAE | RMSE | R-squared |
|---|---:|---:|---:|
| Random Forest | 1.0086 | 1.7615 | 0.5347 |
| CatBoost | 1.0038 | 1.7631 | 0.5338 |

Random Forest achieved the best RMSE and R-squared, while CatBoost achieved the lowest MAE.

### Question 2: Classification

The classification task predicts binary categories based on GlyHb:

- GlyHb > 7.0: Diabetic (1)
- GlyHb <= 7.0: Non-diabetic (0)

The GlyHb column was excluded from the predictors to prevent target leakage.

Models evaluated include Logistic Regression, KNN, Decision Tree, Random Forest, SVM, Gradient Boosting, AdaBoost, XGBoost, CatBoost, and Gaussian Naive Bayes.

**Selected model: CatBoost Classifier**

| Metric | Result |
|---|---:|
| Accuracy | 0.8974 |
| Precision | 0.6111 |
| Recall | 0.9167 |
| F1-score | 0.7333 |
| ROC-AUC | 0.9444 |

Confusion matrix:

| | Predicted Non-diabetic | Predicted Diabetic |
|---|---:|---:|
| Actual Non-diabetic | 59 | 7 |
| Actual Diabetic | 1 | 11 |

## Feature Importance

Permutation feature importance was used to examine the contribution of input features to model performance.

The `stab.glu` variable was the most influential predictor in both regression and classification experiments.

The importance results indicate predictive contribution, not causation.

## Cross-Validation and Optimization

Five-fold cross-validation was used to evaluate model performance.

Hyperparameter tuning was also performed. The original Random Forest regression and CatBoost classification models were retained because the tuned versions did not improve their respective test results.

## Project Structure

```text
Diabetes_Assignment/
|-- DATA_Exploration.py
|-- diabetes.csv
|-- MACHINE LEARNINGreport.docx
|-- requirements.txt
|-- README.md
|-- .gitignore
`-- figures/
    |-- Q1_Regression_Feature_Importance.png
    `-- Q2_Classification_Feature_Importance.png
```

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Execution

Run the Python assignment:

```bash
python DATA_Exploration.py
```

Alternatively, open the Python file in Jupyter-compatible tools or an IDE.

## Limitations

- The dataset contains a relatively small number of observations.
- The classification threshold is an assignment-defined rule and should not be interpreted as an independent medical diagnosis.
- Model performance on this dataset does not establish clinical suitability.
- Predictive feature importance does not establish causal relationships.

## Author

**Kura Lemma**

Software Engineering

Debre Berhan University

## Dataset Reference

HBiostat. Diabetes dataset.

https://hbiostat.org/data/repo/diabetes.csv


## Reproducible modular workflow

The original assignment script and results are preserved. A reusable modular implementation is also available under `src/diabetes_ml/`:

- `config.py`: project paths, features, split settings, and assignment threshold.
- `data.py`: dataset loading, cleaning, and leakage-safe feature/target separation.
- `pipeline.py`: preprocessing pipelines, selected model training, evaluation, and artifact export.
- `tests/test_core.py`: unit tests for cleaning, target leakage prevention, preprocessing, and evaluation metrics.

Install dependencies and run from the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.diabetes_ml.pipeline
```

The modular runner writes trained models to `artifacts/models/`, model and five-fold cross-validation metrics plus confusion matrix and feature-importance CSV files to `artifacts/results/`, and run metadata to `artifacts/run_metadata.json`. A GitHub Actions workflow runs the unit tests on pushes and pull requests. These are generated locally and should only be committed if your course submission requires model binaries.

See [the final technical report](reports/final_report.md) for methodology, previously recorded assignment results, limitations, and future work.
