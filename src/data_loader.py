
import pandas as pd
from pathlib import Path


# Find the main project folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset location
DATASET_PATH = PROJECT_ROOT / "data" / "energydata_complete.csv"


def load_dataset():
    """Load the original energy dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)
    return df


def inspect_dataset(df):

    print("\n========== DATASET SHAPE ==========")
    print(df.shape)

    print("\n========== FIRST FIVE ROWS ==========")
    print(df.head())

    print("\n========== COLUMN NAMES ==========")
    print(df.columns.tolist())

    print("\n========== DATA TYPES ==========")
    print(df.dtypes)

    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    print("\n========== DUPLICATE ROWS ==========")
    print(df.duplicated().sum())

    print("\n========== STATISTICAL SUMMARY ==========")
    print(df.describe())


if __name__ == "__main__":

    dataset = load_dataset()
    inspect_dataset(dataset)
