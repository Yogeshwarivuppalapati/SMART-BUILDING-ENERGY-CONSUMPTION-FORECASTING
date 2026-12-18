
import pandas as pd
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "results" / "cleaned_energy_data.csv"

OUTPUT_PATH = PROJECT_ROOT / "results" / "forecasting_features.csv"


def create_features():

    # Load cleaned dataset
    df = pd.read_csv(INPUT_PATH)

    # Convert date
    df["date"] = pd.to_datetime(df["date"])

    # Sort chronologically
    df = df.sort_values("date").reset_index(drop=True)

    # Target: appliance consumption at the next 10-minute interval
    df["target_next_10min"] = df["Appliances"].shift(-1)

    # Current appliance reading
    df["appliances_current"] = df["Appliances"]

    # Historical lag features
    df["appliances_lag_1"] = df["Appliances"].shift(1)
    df["appliances_lag_2"] = df["Appliances"].shift(2)
    df["appliances_lag_3"] = df["Appliances"].shift(3)

    # Rolling features using current and previous readings
    df["rolling_mean_3"] = (
        df["Appliances"].rolling(window=3).mean()
    )

    df["rolling_mean_6"] = (
        df["Appliances"].rolling(window=6).mean()
    )

    df["rolling_std_3"] = (
        df["Appliances"].rolling(window=3).std()
    )

    # Time-based features
    df["hour"] = df["date"].dt.hour
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month

    # Cyclical hour encoding
    import numpy as np

    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # Remove rows without sufficient historical data
    # or a next-interval target
    df = df.dropna().reset_index(drop=True)

    # Save engineered dataset
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("Feature engineering completed!")
    print("Final feature dataset shape:", df.shape)

    print("\nCreated features:")
    print([
        "appliances_current",
        "appliances_lag_1",
        "appliances_lag_2",
        "appliances_lag_3",
        "rolling_mean_3",
        "rolling_mean_6",
        "rolling_std_3",
        "hour",
        "day_of_week",
        "month",
        "hour_sin",
        "hour_cos",
        "target_next_10min"
    ])

    print("\nFirst five records:")
    print(df.head())

    print("\nSaved dataset:", OUTPUT_PATH)

    return df


if __name__ == "__main__":
    create_features()
