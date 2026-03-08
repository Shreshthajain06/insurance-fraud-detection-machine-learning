from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = BASE_DIR / "artifacts"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "fraud_reported"
RANDOM_STATE = 42
TEST_SIZE = 0.2

LEAKAGE_COLUMNS = [
    "_c39",
]

MODEL_PATH = ARTIFACT_DIR / "best_model.joblib"
PREPROCESSOR_PATH = ARTIFACT_DIR / "preprocessor.joblib"
FEATURE_COLUMNS_PATH = ARTIFACT_DIR / "feature_columns.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics_summary.json"
COMPARISON_CSV_PATH = ARTIFACT_DIR / "model_comparison.csv"
COMPARISON_PLOT_PATH = ARTIFACT_DIR / "model_comparison.png"