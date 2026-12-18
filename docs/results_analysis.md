
# Results and Analysis
## Smart Building Energy Consumption Forecasting

### 1. Introduction

This section presents the results obtained from the smart building energy forecasting system. It discusses model performance, prediction accuracy, model comparison and explainability.

### 2. Dataset Results

The UCI Appliances Energy Prediction dataset was used for model development.

The dataset was examined during data understanding and preprocessing. Records were sorted chronologically, and forecasting features were generated from historical consumption and environmental measurements.

Insert the verified final dataset dimensions here.

### 3. Model Comparison

Five machine learning regression algorithms were compared:

1. Linear Regression
2. Random Forest Regressor
3. Extra Trees Regressor
4. Gradient Boosting Regressor
5. Histogram-Based Gradient Boosting Regressor

The models were compared using validation Mean Absolute Error (MAE).

Insert the actual values from:

results/model_comparison.csv

| Model | Validation MAE |
|---|---:|
| Linear Regression | Insert actual value |
| Random Forest | Insert actual value |
| Extra Trees | Insert actual value |
| Gradient Boosting | Insert actual value |
| Histogram Gradient Boosting | Insert actual value |

### 4. Final Model Evaluation

The selected model was evaluated on the held-out test dataset.

| Evaluation Metric | Actual Result |
|---|---:|
| Best Model | Insert actual model |
| Test MAE | Insert actual value |
| Test RMSE | Insert actual value |
| Test R² | Insert actual value |

### 5. Interpretation of Evaluation Metrics

**Mean Absolute Error (MAE):** Represents the average absolute difference between actual and predicted energy consumption.

**Root Mean Squared Error (RMSE):** Indicates prediction error while giving greater weight to larger errors.

**R-squared (R²):** Indicates how much variation in the target variable is explained by the model.

Discuss these metrics using the actual experimental values.

### 6. Actual vs Predicted Analysis

Insert the actual_vs_predicted.png graph.

Discuss how closely the predicted values follow the actual energy consumption values. Identify periods where the model performs well or struggles.

### 7. SHAP Explainability Analysis

Insert the following generated plots:

- shap_summary.png
- shap_importance.png

Discuss the most influential features based on the actual SHAP results.

Explain whether historical consumption, rolling statistics, time-based features or environmental measurements contribute most to predictions.

Do not assume which features are most important before examining the plots.

### 8. Critical Discussion

Discuss:

- Why the selected model performed better than the alternatives.
- Whether the model captures energy consumption patterns effectively.
- Whether prediction errors increase during high-consumption periods.
- The limitations of the dataset and forecasting approach.
- Whether SHAP improves the interpretability of the forecasting system.

### 9. Conclusion

Summarise the model's actual predictive performance, the important features identified through SHAP, and the practical limitations of the forecasting system.
