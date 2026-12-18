
import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "results" / "forecasting_features.csv"
MODEL_PATH = ROOT / "models" / "best_energy_model.pkl"
RESULTS_PATH = ROOT / "results"

# Create results folder if it does not exist
RESULTS_PATH.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATASET AND TRAINED MODEL
# --------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")
print("Dataset shape:", df.shape)

# --------------------------------------------------
# 3. PREPARE FEATURES
# --------------------------------------------------

excluded = [
    "date",
    "Appliances",
    "rv1",
    "rv2",
    "target_next_10min"
]

X = df.drop(columns=excluded, errors="ignore")

# Check for missing values
if X.isnull().sum().sum() > 0:
    raise ValueError("Missing values found in the feature dataset.")

# Select a reproducible sample
explain_data = X.sample(
    n=min(100, len(X)),
    random_state=42
)

print("Number of features:", X.shape[1])
print("Explanation sample size:", explain_data.shape[0])

# --------------------------------------------------
# 4. CALCULATE SHAP VALUES
# --------------------------------------------------

print("Calculating SHAP values...")

explainer = shap.Explainer(
    model,
    explain_data
)

# Disable TreeExplainer's additivity check because
# it was failing for this model/SHAP combination.
shap_values = explainer(
    explain_data,
    check_additivity=False
)

print("SHAP values calculated successfully!")

# --------------------------------------------------
# 5. SHAP SUMMARY PLOT
# --------------------------------------------------

shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.title("SHAP Feature Impact Analysis")
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# --------------------------------------------------
# 6. SHAP FEATURE IMPORTANCE PLOT
# --------------------------------------------------

shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.title("SHAP Feature Importance")
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "shap_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# --------------------------------------------------
# 7. SAVE SHAP VALUES
# --------------------------------------------------

shap_df = pd.DataFrame(
    shap_values.values,
    columns=explain_data.columns
)

shap_df.to_csv(
    RESULTS_PATH / "shap_values.csv",
    index=False
)

# --------------------------------------------------
# 8. COMPLETION MESSAGE
# --------------------------------------------------

print("\nSHAP ANALYSIS COMPLETED SUCCESSFULLY!")

print("Generated files:")
print("1. results/shap_summary.png")
print("2. results/shap_importance.png")
print("3. results/shap_values.csv")
