import pandas as pd
import pytest
from fraud_detection.data import FEATURES, TARGET, load_dataset

def test_missing_dataset_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")

def test_schema_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({TARGET: [0, 1]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_dataset(path)
