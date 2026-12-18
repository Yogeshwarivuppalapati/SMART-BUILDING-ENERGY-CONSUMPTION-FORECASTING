
import pandas as pd
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "energydata_complete.csv"
OUTPUT_PATH = PROJECT_ROOT / "results" / "cleaned_energy_data.csv"


def preprocess_data():

    # Load original dataset
    df = pd.read_csv(DATA_PATH)

    print("Original dataset shape:", df.shape)

    # Convert date column
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Check invalid dates
    invalid_dates = df["date"].isna().sum()
    print("Invalid dates:", invalid_dates)

    # Remove records with invalid timestamps
    df = df.dropna(subset=["date"])

    # Sort records chronologically
    df = df.sort_values("date").reset_index(drop=True)

    # Check duplicate timestamps
    duplicate_dates = df["date"].duplicated().sum()
    print("Duplicate timestamps:", duplicate_dates)

    # Check missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # Save chronological dataset
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nPreprocessing completed!")
    print("Final dataset shape:", df.shape)
    print("Saved to:", OUTPUT_PATH)

    return df


if __name__ == "__main__":
    preprocess_data()
