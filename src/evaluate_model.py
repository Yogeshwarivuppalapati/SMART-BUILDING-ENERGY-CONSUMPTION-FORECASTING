
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Load saved results
comparison = pd.read_csv(
    RESULTS / "model_comparison.csv"
)

predictions = pd.read_csv(
    RESULTS / "test_predictions.csv"
)

# Graph 1: Model comparison
plt.figure(figsize=(12, 6))

sns.barplot(
    data=comparison,
    x="Model",
    y="MAE"
)

plt.title("Model Comparison - MAE")
plt.xlabel("Machine Learning Models")
plt.ylabel("MAE (Wh)")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(RESULTS / "model_comparison_mae.png", dpi=300)
plt.show()


# Graph 2: Actual vs Predicted
plt.figure(figsize=(8, 7))

plt.scatter(
    predictions["Actual"],
    predictions["Predicted"],
    alpha=0.4
)

minimum = min(
    predictions["Actual"].min(),
    predictions["Predicted"].min()
)

maximum = max(
    predictions["Actual"].max(),
    predictions["Predicted"].max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title("Actual vs Predicted Energy Consumption")
plt.xlabel("Actual Energy (Wh)")
plt.ylabel("Predicted Energy (Wh)")
plt.tight_layout()

plt.savefig(RESULTS / "actual_vs_predicted.png", dpi=300)
plt.show()


# Graph 3: Residual distribution
predictions["Residual"] = (
    predictions["Actual"] - predictions["Predicted"]
)

plt.figure(figsize=(10, 6))

sns.histplot(
    predictions["Residual"],
    bins=40,
    kde=True
)

plt.axvline(0, linestyle="--")

plt.title("Prediction Residual Distribution")
plt.xlabel("Prediction Error (Wh)")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(RESULTS / "residual_distribution.png", dpi=300)
plt.show()


# Graph 4: Actual vs Predicted timeline
plt.figure(figsize=(15, 6))

plt.plot(
    predictions["Actual"].values[:300],
    label="Actual"
)

plt.plot(
    predictions["Predicted"].values[:300],
    label="Predicted"
)

plt.title("Actual vs Predicted - First 300 Test Records")
plt.xlabel("Test Record")
plt.ylabel("Energy Consumption (Wh)")
plt.legend()
plt.tight_layout()

plt.savefig(RESULTS / "prediction_timeline.png", dpi=300)
plt.show()

print("MODEL EVALUATION COMPLETED!")
print("All four graphs saved in:", RESULTS)
