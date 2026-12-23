import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from catboost import CatBoostClassifier

from .config import (DATA_PATH, OUTPUT_DIR, RANDOM_STATE, TEST_SIZE,
                     NUMERIC_FEATURES, CATEGORICAL_FEATURES)
from .data import load_dataset, clean_dataset, split_features_target


def build_preprocessor():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric", numeric, NUMERIC_FEATURES),
                              ("categorical", categorical, CATEGORICAL_FEATURES)])


def run_pipeline(data_path=DATA_PATH, output_dir=OUTPUT_DIR):
    """Train selected baseline pipelines, evaluate, and persist reproducible outputs."""
    output_dir = output_dir
    models_dir = output_dir / "models"
    results_dir = output_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    cleaned = clean_dataset(load_dataset(data_path))
    X, y_reg, y_cls = split_features_target(cleaned)
    X_train, X_test, yr_train, yr_test = train_test_split(
        X, y_reg, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X, y_cls, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_cls)

    reg = Pipeline([("preprocess", build_preprocessor()),
                    ("model", RandomForestRegressor(n_estimators=100,
                                                    random_state=RANDOM_STATE,
                                                    n_jobs=-1))])
    clf = Pipeline([("preprocess", build_preprocessor()),
                    ("model", CatBoostClassifier(verbose=False,
                                                  random_seed=RANDOM_STATE,
                                                  allow_writing_files=False))])
    # Cross-validation uses training data only; preprocessing is fitted per fold.
    reg_cv = cross_validate(reg, X_train, yr_train, cv=5,
                            scoring={"MAE": "neg_mean_absolute_error",
                                     "RMSE": "neg_root_mean_squared_error",
                                     "R2": "r2"}, n_jobs=-1)
    cls_cv = cross_validate(clf, Xc_train, yc_train, cv=5,
                            scoring={"Accuracy": "accuracy", "Precision": "precision",
                                     "Recall": "recall", "F1": "f1", "ROC_AUC": "roc_auc"},
                            n_jobs=1)
    cv_rows = []
    for metric, values in reg_cv.items():
        if metric.startswith("test_"):
            name = metric.removeprefix("test_")
            vals = -values if name in {"MAE", "RMSE"} else values
            cv_rows.append({"task": "regression", "metric": name,
                            "mean": vals.mean(), "std": vals.std()})
    for metric, values in cls_cv.items():
        if metric.startswith("test_"):
            cv_rows.append({"task": "classification", "metric": metric.removeprefix("test_"),
                            "mean": values.mean(), "std": values.std()})
    pd.DataFrame(cv_rows).to_csv(results_dir / "cross_validation_results.csv", index=False)

    reg.fit(X_train, yr_train)
    clf.fit(Xc_train, yc_train)
    reg_pred = reg.predict(X_test)
    cls_pred = clf.predict(Xc_test).astype(int).ravel()
    cls_prob = clf.predict_proba(Xc_test)[:, 1]

    metrics = [
        {"task": "regression", "model": "RandomForestRegressor",
         "MAE": mean_absolute_error(yr_test, reg_pred),
         "RMSE": mean_squared_error(yr_test, reg_pred) ** 0.5,
         "R2": r2_score(yr_test, reg_pred)},
        {"task": "classification", "model": "CatBoostClassifier",
         "Accuracy": accuracy_score(yc_test, cls_pred),
         "Precision": precision_score(yc_test, cls_pred, zero_division=0),
         "Recall": recall_score(yc_test, cls_pred, zero_division=0),
         "F1": f1_score(yc_test, cls_pred, zero_division=0),
         "ROC_AUC": roc_auc_score(yc_test, cls_prob)},
    ]
    pd.DataFrame(metrics).to_csv(results_dir / "model_metrics.csv", index=False)
    pd.DataFrame(confusion_matrix(yc_test, cls_pred),
                 index=["actual_0", "actual_1"],
                 columns=["predicted_0", "predicted_1"]).to_csv(
                     results_dir / "classification_confusion_matrix.csv")
    reg_names = reg.named_steps["preprocess"].get_feature_names_out()
    reg_importance = reg.named_steps["model"].feature_importances_
    pd.DataFrame({"feature": reg_names, "importance": reg_importance}).sort_values(
        "importance", ascending=False).to_csv(
            results_dir / "regression_feature_importance.csv", index=False)
    cls_names = clf.named_steps["preprocess"].get_feature_names_out()
    cls_importance = clf.named_steps["model"].feature_importances_
    pd.DataFrame({"feature": cls_names, "importance": cls_importance}).sort_values(
        "importance", ascending=False).to_csv(
            results_dir / "classification_feature_importance.csv", index=False)
    joblib.dump(reg, models_dir / "random_forest_regression.joblib")
    joblib.dump(clf, models_dir / "catboost_classification.joblib")
    metadata = {"rows_after_cleaning": len(cleaned), "features": X.columns.tolist(),
                "classification_rule": "glyhb > 7.0 (assignment-defined; not diagnosis)",
                "random_state": RANDOM_STATE, "test_size": TEST_SIZE,
                "models": ["RandomForestRegressor", "CatBoostClassifier"]}
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return pd.DataFrame(metrics)


if __name__ == "__main__":
    print(run_pipeline().to_string(index=False))
