import pandas as pd
from .config import DATA_PATH, NUMERIC_FEATURES, CATEGORICAL_FEATURES


def load_dataset(path=DATA_PATH):
    """Load the original HBiostat CSV from a local path."""
    return pd.read_csv(path)


def clean_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Apply the assignment's documented cleaning rules without mutating input."""
    required = {"glyhb", "id", "bp.2s", "bp.2d"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    cleaned = data.dropna(subset=["glyhb"]).copy()
    cleaned = cleaned.drop(columns=["id", "bp.2s", "bp.2d"])
    return cleaned.reset_index(drop=True)


def split_features_target(data: pd.DataFrame):
    """Return regression X/y and classification X/y, excluding GlyHb from X."""
    expected = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["glyhb"])
    missing = expected.difference(data.columns)
    if missing:
        raise ValueError(f"Cleaned dataset is missing columns: {sorted(missing)}")
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y_regression = data["glyhb"].astype(float).copy()
    y_classification = (y_regression > 7.0).astype(int)
    return X, y_regression, y_classification
