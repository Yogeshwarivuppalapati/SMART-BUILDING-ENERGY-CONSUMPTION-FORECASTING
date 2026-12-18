
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Building Energy Forecasting",
    page_icon="⚡",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    features = pd.read_csv(RESULTS / "forecasting_features.csv")
    predictions = pd.read_csv(RESULTS / "test_predictions.csv")
    comparison = pd.read_csv(RESULTS / "model_comparison.csv")
    metrics = pd.read_csv(RESULTS / "final_test_metrics.csv")
    return features, predictions, comparison, metrics

st.title("⚡ Smart Building Energy Consumption Forecasting")
st.write(
    "An interactive dashboard for analysing building energy "
    "consumption and machine learning forecasting performance."
)

try:
    df, predictions, comparison, metrics = load_data()

except FileNotFoundError as error:
    st.error(f"Required result file is missing: {error}")
    st.stop()

# --------------------------------------------------
# 3. KEY PERFORMANCE INDICATORS
# --------------------------------------------------

st.header("Model Performance")

metric = metrics.iloc[0]

col1, col2, col3 = st.columns(3)

col1.metric(
    "Best Model",
    str(metric["Best_Model"])
)

col2.metric(
    "Test MAE",
    f'{metric["Test_MAE"]:.2f} Wh'
)

col3.metric(
    "Test RMSE",
    f'{metric["Test_RMSE"]:.2f} Wh'
)

st.metric(
    "Test R² Score",
    f'{metric["Test_R2"]:.3f}'
)

st.divider()

# --------------------------------------------------
# 4. DATASET OVERVIEW
# --------------------------------------------------

st.header("Dataset Overview")

col1, col2 = st.columns(2)

col1.metric("Total Records", f"{len(df):,}")
col2.metric("Total Features", str(df.shape[1]))

st.subheader("Sample Dataset")
st.dataframe(df.head(10), use_container_width=True)

# --------------------------------------------------
# 5. ENERGY CONSUMPTION ANALYSIS
# --------------------------------------------------

st.header("Energy Consumption Analysis")

if "Appliances" in df.columns:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df["Appliances"].head(500))
    ax.set_title("Appliance Energy Consumption")
    ax.set_xlabel("Record")
    ax.set_ylabel("Energy Consumption (Wh)")
    st.pyplot(fig)
    plt.close(fig)

# --------------------------------------------------
# 6. MODEL COMPARISON
# --------------------------------------------------

st.header("Machine Learning Model Comparison")

st.dataframe(comparison, use_container_width=True)

if "Model" in comparison.columns and "MAE" in comparison.columns:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(comparison["Model"], comparison["MAE"])
    ax.set_title("Model Comparison - MAE")
    ax.set_ylabel("Mean Absolute Error (Wh)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# --------------------------------------------------
# 7. ACTUAL VS PREDICTED
# --------------------------------------------------

st.header("Actual vs Predicted Energy Consumption")

if {"Actual", "Predicted"}.issubset(predictions.columns):
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        predictions["Actual"].values[:300],
        label="Actual"
    )

    ax.plot(
        predictions["Predicted"].values[:300],
        label="Predicted"
    )

    ax.set_xlabel("Test Record")
    ax.set_ylabel("Energy Consumption (Wh)")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

# --------------------------------------------------
# 8. SHAP EXPLAINABILITY
# --------------------------------------------------

st.header("Explainable AI - SHAP Analysis")

summary_path = RESULTS / "shap_summary.png"
importance_path = RESULTS / "shap_importance.png"

if summary_path.exists():
    st.subheader("SHAP Feature Impact")
    st.image(str(summary_path), use_container_width=True)
else:
    st.warning("SHAP summary image is not available yet.")

if importance_path.exists():
    st.subheader("SHAP Feature Importance")
    st.image(str(importance_path), use_container_width=True)
else:
    st.warning("SHAP importance image is not available yet.")

# --------------------------------------------------
# 9. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "M516 Project | Smart Building Energy Consumption Forecasting"
)

st.success("Dashboard loaded successfully!")
