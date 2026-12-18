
# Project Methodology
## Smart Building Energy Consumption Forecasting

### 1. Introduction

This project follows a structured machine learning methodology to analyse and forecast energy consumption in a smart building. The methodology includes dataset understanding, exploratory data analysis, preprocessing, feature engineering, model development, evaluation and explainability.

### 2. Dataset Collection

The project uses the Appliances Energy Prediction dataset from the UCI Machine Learning Repository.

Dataset URL:
https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction

The dataset contains appliance energy consumption measurements and environmental sensor readings.

The target variable is Appliances, which represents appliance energy consumption in watt-hours (Wh).

### 3. Data Understanding

The dataset was inspected to understand:
- Number of observations and features.
- Column names and data types.
- Missing values.
- Duplicate observations.
- Statistical distributions.

### 4. Exploratory Data Analysis

Exploratory Data Analysis was conducted using Pandas, Matplotlib and Seaborn.

The analysis examined:
- Energy consumption over time.
- Hourly and daily consumption patterns.
- Relationships between environmental variables and energy consumption.
- Correlations between numerical features.
- Distribution and potential outliers in energy consumption.

### 5. Data Preprocessing

The preprocessing stage included:
- Converting the date column into datetime format.
- Sorting records chronologically.
- Checking invalid timestamps.
- Checking duplicate timestamps.
- Examining missing values.

The cleaned dataset was saved for subsequent feature engineering.

### 6. Feature Engineering

The forecasting target was created using the next recorded Appliances value.

Additional features included:
- Current appliance consumption.
- Previous consumption values (lag features).
- Rolling mean features.
- Rolling standard deviation.
- Hour of day.
- Day of week.
- Month.
- Cyclical hour encoding using sine and cosine transformations.

The one-step-ahead target represents the next recorded observation. Its exact time horizon depends on the timestamp interval.

### 7. Model Development

The dataset was divided chronologically into training, validation and testing subsets.

The following regression algorithms were compared:

- Linear Regression
- Random Forest Regressor
- Extra Trees Regressor
- Gradient Boosting Regressor
- Histogram-Based Gradient Boosting Regressor

The validation dataset was used for model selection. The final selected model was evaluated on the held-out test dataset.

### 8. Model Evaluation

The selected model was evaluated using:

**Mean Absolute Error (MAE):** Measures the average absolute prediction error.

**Root Mean Squared Error (RMSE):** Penalises larger prediction errors more heavily.

**R-squared (R²):** Measures the proportion of target variance explained by the model.

Actual evaluation values are reported separately in the results analysis document.

### 9. Explainable AI

SHAP (SHapley Additive exPlanations) was used to investigate feature contributions to model predictions.

The analysis includes:
- SHAP summary plot.
- SHAP feature importance plot.

These visualisations help interpret which input features influence the model's predictions.

### 10. Dashboard Development

A Streamlit dashboard was developed to present:
- Dataset information.
- Energy consumption patterns.
- Model comparison.
- Actual and predicted values.
- Model performance metrics.
- SHAP explainability visualisations.

### 11. Software and Libraries

The project uses:
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- SHAP
- Joblib
- Streamlit
- Pytest

### 12. Methodological Limitations

The methodology has several limitations:
- The dataset represents a particular building and may not generalise to all buildings.
- The model relies on historical observations and available sensor measurements.
- A chronological holdout evaluation does not establish performance across every seasonal or operational condition.
- SHAP feature contributions explain model behaviour but do not establish causal relationships.
- The next-observation forecast horizon depends on the regularity of timestamps.
