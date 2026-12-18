
# Smart Building Energy Consumption Forecasting

## 1. Project Overview

This project develops a machine learning-based system to analyse and forecast energy consumption in a smart building.

The system uses historical appliance energy consumption and environmental sensor measurements to predict future energy consumption.

It also uses Explainable AI (SHAP) to understand the influence of different features on model predictions.

## 2. Project Objectives

- Analyse historical building energy consumption.
- Perform data cleaning and preprocessing.
- Explore energy consumption patterns.
- Develop time-series forecasting features.
- Train and compare machine learning models.
- Evaluate forecasting performance.
- Explain model predictions using SHAP.
- Develop an interactive Streamlit dashboard.

## 3. Dataset

Dataset: Appliances Energy Prediction Dataset

Source: UCI Machine Learning Repository

Link: https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction

The dataset contains appliance energy consumption measurements and environmental sensor readings.

Target variable: Appliances

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SHAP
- Joblib
- Streamlit
- Pytest
- VS Code

## 5. Project Structure

```text
M516_Smart_Building_Energy_Forecasting/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── energydata_complete.csv
│
├── docs/
│
├── models/
│   └── best_energy_model.pkl
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   └── 02_eda.ipynb
│
├── results/
│
├── screenshots/
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── explain_model.py
│
├── tests/
│   └── test_preprocessing.py
│
├── main.py
└── requirements.txt
```

## 6. Methodology

### Step 1: Data Understanding
Inspect the dataset, identify variables, examine data types and understand the target variable.

### Step 2: Exploratory Data Analysis
Visualise consumption patterns, hourly trends, daily trends and relationships between sensor variables.

### Step 3: Data Preprocessing
Convert timestamps, sort observations chronologically and check missing values and duplicate timestamps.

### Step 4: Feature Engineering
Create lag features, rolling statistics and time-based features.

### Step 5: Model Training
Train and compare multiple machine learning regression models using chronological data splits.

### Step 6: Model Evaluation
Evaluate the selected model using MAE, RMSE and R² on the held-out test data.

### Step 7: Explainable AI
Use SHAP to examine feature contributions to model predictions.

### Step 8: Dashboard Development
Build an interactive dashboard using Streamlit.

## 7. How to Run the Project

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Data Preprocessing

```bash
python src/preprocessing.py
```

### Run Feature Engineering

```bash
python src/feature_engineering.py
```

### Train the Model

```bash
python src/train_model.py
```

### Evaluate the Model

```bash
python src/evaluate_model.py
```

### Run SHAP Explainability

```bash
python src/explain_model.py
```

### Run the Dashboard

```bash
streamlit run app/streamlit_app.py
```

### Run Tests

```bash
python -m pytest tests/ -v
```

## 8. Model Evaluation

The forecasting models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)

Insert the actual results from the final model evaluation here.

## 9. Explainable AI

SHAP is used to analyse the contribution of input features to model predictions.

The generated SHAP summary and feature importance plots are stored in the results folder.

## 10. Conclusion

This project demonstrates a machine learning workflow for smart building energy consumption forecasting, including data analysis, feature engineering, model evaluation, explainability and dashboard development.

Final conclusions will be based on the actual experimental results.
