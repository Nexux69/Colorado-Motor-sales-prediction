# Colorado Motor Sales Prediction

## Overview  
A machine learning project to forecast motor vehicle sales in Colorado using historical data, feature engineering, and predictive analytics techniques. The goal is to provide accurate, actionable forecasts for stakeholders such as dealerships, policymakers, and industry analysts.

## Motivation  
Anticipating trends in vehicle sales is crucial for optimizing inventory, planning marketing strategies, and informing policy decisions. Accurate sales predictions help dealerships reduce costs, avoid stockouts or overstocking, and respond to changing market conditions. Policymakers can use these forecasts to anticipate tax revenues, plan infrastructure, and understand economic health.

- **Data Preprocessing:**
  - Cleaning: remove duplicates, handle inconsistent formatting
  - Missing values: impute or remove
  - Outlier detection and treatment
  - Feature normalization and encoding for categorical variables

## Methods  
- **Exploratory Data Analysis (EDA):**
  - Time series visualizations, trend and seasonality decomposition
  - Correlation heatmaps, distribution plots
- **Feature Engineering:**
  - Lagged sales variables, moving averages
  - One-hot encoding for categorical fields (vehicle type, region)
  - Integration of external economic indicators
- **Model(s) Used:**
  - Baseline: Linear Regression, ARIMA
  - Tree-based: Random Forest, XGBoost
  - Advanced: Prophet, LSTM (optional/future)
- **Model Selection / Validation:**
  - Train/test split, cross-validation
  - Evaluation metrics: RMSE, MAE, R²

## Results  
- **Performance Metrics:**  
  - RMSE, MAE, R² for each model
- **Plots:**  
  - Predicted vs. actual sales
  - Residual analysis
- **Insights:**  
  - Feature importance
  - Time periods/drivers of high or low prediction accuracy
  - Business implications and recommendations


- **Dependencies:**
  - Python 3.8+
  - pandas, scikit-learn, matplotlib, seaborn, xgboost, statsmodels, prophet (optional)
- **Reproducibility:**
  - Data folder structure:  
    ```
    data/
      raw/
      processed/
    notebooks/
    src/
    ```
  - Example command line arguments (if using scripts):  
    ```
    python src/train_model.py --config configs/config.yaml
    ```

## Future Work  
- Incorporate more granular features (e.g., dealership promotions, weather data)
- Try deep learning models (LSTM/GRU)
- Automate data pipelines
- Deploy as a web dashboard or API for real-time forecasts
- Explore transfer learning from other states' data
