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

    def test_classification_target_uses_assignment_threshold_and_no_leakage(self):
        cleaned = clean_dataset(self.raw)
        X, y_reg, y_cls = split_features_target(cleaned)
        self.assertNotIn("glyhb", X.columns)
        self.assertEqual(y_cls.tolist(), [0, 1])
        self.assertEqual(y_reg.tolist(), [5.0, 8.0])

    def test_preprocessor_is_constructed(self):
        self.assertIsNotNone(build_preprocessor())

    def test_regression_metrics(self):
        scores = regression_metrics([1, 2, 3], [1, 2, 4])
        self.assertAlmostEqual(scores["MAE"], 1 / 3)
        self.assertAlmostEqual(scores["RMSE"], (1 / 3) ** 0.5)

    def test_classification_metrics(self):
        scores = classification_metrics([0, 1, 1, 0], [0, 1, 0, 0],
                                        [0.1, 0.9, 0.4, 0.2])
        self.assertEqual(scores["Accuracy"], 0.75)
        self.assertAlmostEqual(scores["F1"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
