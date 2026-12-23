from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "diabetes.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts"
RANDOM_STATE = 42
TEST_SIZE = 0.20
GLYHB_THRESHOLD = 7.0  # Assignment-defined threshold; not a medical diagnosis.
NUMERIC_FEATURES = [
    "chol", "stab.glu", "hdl", "ratio", "age", "height", "weight",
    "bp.1s", "bp.1d", "waist", "hip", "time.ppn",
]
CATEGORICAL_FEATURES = ["location", "gender", "frame"]
