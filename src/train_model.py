
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    GradientBoostingRegressor
)

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "results" / "forecasting_features.csv"
MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. MODEL TRAINING FUNCTION
# ==========================================

def train_models():

    print("\nLoading forecasting dataset...")

    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    print("Dataset shape:", df.shape)

    # ======================================
    # 3. SELECT FEATURES AND TARGET
    # ======================================

    excluded_columns = [
        "date",
        "Appliances",
        "rv1",
        "rv2",
        "target_next_10min"
    ]

    X = df.drop(columns=excluded_columns)
    y = df["target_next_10min"]

    # ======================================
    # 4. CHRONOLOGICAL DATA SPLITTING
    # ======================================

    n = len(df)

    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    X_val = X.iloc[train_end:validation_end]
    y_val = y.iloc[train_end:validation_end]

    X_test = X.iloc[validation_end:]
    y_test = y.iloc[validation_end:]

    print("\n========== DATA SPLIT ==========")

    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Testing records:", len(X_test))
    print("Number of features:", X.shape[1])

    # ======================================
    # 5. DEFINE MACHINE LEARNING MODELS
    # ======================================

    models = {

        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ),

        "Histogram Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.05,
            max_leaf_nodes=15,
            random_state=42
        )
    }

    results = []
    trained_models = {}

    # ======================================
    # 6. PERSISTENCE BASELINE
    # ======================================

    print("\nEvaluating persistence baseline...")

    baseline_predictions = X_val["appliances_current"]

    baseline_mae = mean_absolute_error(
        y_val, baseline_predictions
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(y_val, baseline_predictions)
    )

    baseline_r2 = r2_score(
        y_val, baseline_predictions
    )

    results.append({
        "Model": "Persistence Baseline",
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "R2": baseline_r2
    })

    print("Baseline MAE:", round(baseline_mae, 4))
    print("Baseline RMSE:", round(baseline_rmse, 4))
    print("Baseline R2:", round(baseline_r2, 4))

    # ======================================
    # 7. TRAIN AND VALIDATE MODELS
    # ======================================

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        validation_predictions = model.predict(X_val)

        val_mae = mean_absolute_error(
            y_val, validation_predictions
        )

        val_rmse = np.sqrt(
            mean_squared_error(y_val, validation_predictions)
        )

        val_r2 = r2_score(
            y_val, validation_predictions
        )

        results.append({
            "Model": name,
            "MAE": val_mae,
            "RMSE": val_rmse,
            "R2": val_r2
        })

        trained_models[name] = model

        print(f"Validation MAE: {val_mae:.4f}")
        print(f"Validation RMSE: {val_rmse:.4f}")
        print(f"Validation R2: {val_r2:.4f}")

    # ======================================
    # 8. COMPARE VALIDATION RESULTS
    # ======================================

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="MAE"
    ).reset_index(drop=True)

    print("\n========== VALIDATION MODEL COMPARISON ==========")

    print(results_df.to_string(index=False))

    results_df.to_csv(
        RESULT_DIR / "model_comparison.csv",
        index=False
    )

    # Select best ML model using validation MAE.
    # Do not select the persistence baseline as the final model.

    best_name = min(
        trained_models,
        key=lambda name: next(
            item["MAE"]
            for item in results
            if item["Model"] == name
        )
    )

    best_model = trained_models[best_name]

    print("\nSelected model:", best_name)

    # ======================================
    # 9. FINAL TEST EVALUATION
    # ======================================

    print("\nEvaluating selected model on test data...")

    test_predictions = best_model.predict(X_test)

    test_mae = mean_absolute_error(
        y_test, test_predictions
    )

    test_rmse = np.sqrt(
        mean_squared_error(y_test, test_predictions)
    )

    test_r2 = r2_score(
        y_test, test_predictions
    )

    print("\n========== FINAL TEST RESULTS ==========")

    print("Best model:", best_name)
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Test R2: {test_r2:.4f}")

    # ======================================
    # 10. SAVE BEST MODEL
    # ======================================

    model_path = MODEL_DIR / "best_energy_model.pkl"

    joblib.dump(best_model, model_path)

    # ======================================
    # 11. SAVE TEST PREDICTIONS
    # ======================================

    predictions_df = pd.DataFrame({

        "Actual": y_test.values,

        "Predicted": test_predictions,

        "Residual": y_test.values - test_predictions

    })

    predictions_df.to_csv(
        RESULT_DIR / "test_predictions.csv",
        index=False
    )

    # ======================================
    # 12. SAVE FINAL TEST METRICS
    # ======================================

    final_metrics = pd.DataFrame([{

        "Best_Model": best_name,

        "Test_MAE": test_mae,

        "Test_RMSE": test_rmse,

        "Test_R2": test_r2

    }])

    final_metrics.to_csv(
        RESULT_DIR / "final_test_metrics.csv",
        index=False
    )

    print("\n========== SAVING COMPLETED ==========")

    print("Best model:", model_path)

    print("Model comparison saved.")

    print("Test predictions saved.")

    print("Final metrics saved.")

    print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")


# ==========================================
# 13. RUN PROGRAM
# ==========================================

if __name__ == "__main__":

    train_models()
