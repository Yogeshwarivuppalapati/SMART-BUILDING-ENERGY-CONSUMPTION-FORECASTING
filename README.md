# SMART-BUILDING-ENERGY-CONSUMPTION-FORECASTING
SMART BUILDING ENERGY CONSUMPTION FORECASTING
# Smart Building Energy Consumption Forecasting

**1. Project Overview:** Develops a machine learning system to analyse and forecast smart building energy consumption using historical energy and environmental sensor data.

**2. Objectives:** Data analysis, preprocessing, feature engineering, model training, performance evaluation, SHAP explainability and Streamlit dashboard development.

**3. Dataset:** UCI Appliances Energy Prediction Dataset.  
Source: https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction  
Target variable: `Appliances`.

**4. Technologies:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, SHAP, Joblib, Streamlit, Pytest and VS Code.

**5. Project Structure:** `app/`, `data/`, `docs/`, `models/`, `notebooks/`, `results/`, `screenshots/`, `src/`, `tests/`, `main.py` and `requirements.txt`.

**6. Methodology:**
- Data understanding and exploratory data analysis.
- Timestamp cleaning and preprocessing.
- Lag, rolling statistical and time-based feature engineering.
- Machine learning model training using chronological data splits.
- Evaluation using MAE, RMSE and R².
- SHAP-based model explainability.
- Interactive dashboard development using Streamlit.

**7. Execution Commands:**
```bash
pip install -r requirements.txt
python src/preprocessing.py
python src/feature_engineering.py
python src/train_model.py
python src/evaluate_model.py
python src/explain_model.py
streamlit run app/streamlit_app.py
python -m pytest tests/ -v
```

**8. Model Evaluation:** Compare forecasting models using MAE, RMSE and R². Add actual experimental results after evaluation.

**9. Explainable AI:** SHAP identifies the contribution of input features to model predictions. Visualisations are saved in `results/`.

**10. Conclusion:** The project demonstrates an end-to-end machine learning workflow for smart building energy forecasting, from data preparation to explainability and dashboard development.
