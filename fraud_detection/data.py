"""Dataset loading and schema validation."""
from pathlib import Path
import pandas as pd

FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
TARGET = "Class"

def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Download it from Kaggle; see README.")
    frame = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if frame[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Dataset contains missing values in required columns.")
    labels = set(frame[TARGET].unique())
    if not labels.issubset({0, 1}) or len(labels) != 2:
        raise ValueError(f"{TARGET} must contain both binary classes 0 and 1; found {labels}.")
    return frame[FEATURES + [TARGET]].copy()

def validate_dataset(path: str | Path) -> dict:
    frame = load_dataset(path)
    counts = frame[TARGET].value_counts().sort_index()
    return {
        "rows": int(len(frame)),
        "features": len(FEATURES),
        "legitimate": int(counts.get(0, 0)),
        "fraud": int(counts.get(1, 0)),
        "fraud_rate": float(frame[TARGET].mean()),
    }
