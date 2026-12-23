import unittest
import pandas as pd

from src.diabetes_ml.data import clean_dataset, split_features_target
from src.diabetes_ml.pipeline import build_preprocessor
from src.diabetes_ml.evaluation import regression_metrics, classification_metrics


class DataPreparationTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame({
            "id": [1, 2, 3], "chol": [200, 210, 220], "stab.glu": [80, 90, 100],
            "hdl": [50, 45, 40], "ratio": [4.0, 4.7, 5.5], "glyhb": [5.0, 8.0, None],
            "location": ["A", "B", "A"], "age": [30, 40, 50],
            "gender": ["female", "male", "female"], "height": [60, 65, 70],
            "weight": [120, 150, 180], "frame": ["small", "medium", "large"],
            "bp.1s": [110, 120, 130], "bp.1d": [70, 80, 90],
            "bp.2s": [None, None, None], "bp.2d": [None, None, None],
            "waist": [30, 35, 40], "hip": [35, 40, 45], "time.ppn": [60, 120, 180]
        })

    def test_cleaning_drops_missing_target_and_unused_columns(self):
        cleaned = clean_dataset(self.raw)
        self.assertEqual(len(cleaned), 2)
        self.assertFalse({"id", "bp.2s", "bp.2d"}.intersection(cleaned.columns))

    def test_cleaning_does_not_mutate_original_dataframe(self):
        original = self.raw.copy(deep=True)
        clean_dataset(self.raw)
        pd.testing.assert_frame_equal(self.raw, original)

    def test_cleaning_rejects_missing_required_columns(self):
        incomplete = self.raw.drop(columns=["glyhb"])
        with self.assertRaises(ValueError):
            clean_dataset(incomplete)

    def test_classification_target_uses_assignment_threshold_and_no_leakage(self):
        cleaned = clean_dataset(self.raw)
        X, y_reg, y_cls = split_features_target(cleaned)
        self.assertNotIn("glyhb", X.columns)
        self.assertEqual(y_cls.tolist(), [0, 1])
        self.assertEqual(y_reg.tolist(), [5.0, 8.0])

    def test_threshold_boundary_is_strictly_greater_than_seven(self):
        boundary_data = self.raw.iloc[:2].copy()
        boundary_data["glyhb"] = [7.0, 7.01]
        cleaned = clean_dataset(boundary_data)
        _, _, y_cls = split_features_target(cleaned)
        self.assertEqual(y_cls.tolist(), [0, 1])

    def test_preprocessor_is_constructed(self):
        self.assertIsNotNone(build_preprocessor())

    def test_preprocessor_handles_unseen_categories(self):
        cleaned = clean_dataset(self.raw)
        X, _, _ = split_features_target(cleaned)
        preprocessor = build_preprocessor()
        preprocessor.fit(X.iloc[[0]])
        transformed = preprocessor.transform(X.iloc[[1]])
        self.assertEqual(transformed.shape[0], 1)

    def test_preprocessor_imputes_missing_numeric_and_categorical_values(self):
        cleaned = clean_dataset(self.raw)
        X, _, _ = split_features_target(cleaned)
        X.loc[X.index[0], "age"] = float("nan")
        X.loc[X.index[1], "gender"] = None
        preprocessor = build_preprocessor()
        transformed = preprocessor.fit_transform(X)
        self.assertEqual(transformed.shape[0], 2)
        self.assertEqual(transformed.shape[1] > 0, True)

    def test_regression_metrics(self):
        scores = regression_metrics([1, 2, 3], [1, 2, 4])
        self.assertAlmostEqual(scores["MAE"], 1 / 3)
        self.assertAlmostEqual(scores["RMSE"], (1 / 3) ** 0.5)

    def test_classification_metrics(self):
        scores = classification_metrics([0, 1, 1, 0], [0, 1, 0, 0],
                                        [0.1, 0.9, 0.4, 0.2])
        self.assertEqual(scores["Accuracy"], 0.75)
        self.assertAlmostEqual(scores["F1"], 2 / 3)

    def test_classification_metrics_handle_no_positive_predictions(self):
        scores = classification_metrics([0, 1, 1, 0], [0, 0, 0, 0],
                                        [0.1, 0.4, 0.3, 0.2])
        self.assertEqual(scores["Precision"], 0.0)
        self.assertEqual(scores["Recall"], 0.0)
        self.assertEqual(scores["F1"], 0.0)


if __name__ == "__main__":
    unittest.main()
