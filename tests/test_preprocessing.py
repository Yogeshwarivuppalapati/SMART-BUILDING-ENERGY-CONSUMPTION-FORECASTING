
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results" / "cleaned_energy_data.csv"
FEATURE_PATH = ROOT / "results" / "forecasting_features.csv"


def test_cleaned_dataset_exists():
    assert DATA_PATH.exists()


def test_feature_dataset_exists():
    assert FEATURE_PATH.exists()


def test_cleaned_dataset_has_no_missing_values():
    df = pd.read_csv(DATA_PATH)
    assert df.isnull().sum().sum() == 0


def test_feature_dataset_has_target():
    df = pd.read_csv(FEATURE_PATH)
    assert "target_next_10min" in df.columns


def test_feature_dataset_has_lag_features():
    df = pd.read_csv(FEATURE_PATH)

    required_features = [
        "appliances_current",
        "appliances_lag_1",
        "appliances_lag_2",
        "appliances_lag_3"
    ]

    for feature in required_features:
        assert feature in df.columns


def test_target_values_are_not_missing():
    df = pd.read_csv(FEATURE_PATH)
    assert df["target_next_10min"].notna().all()
