# 📈 TSLA Stock Price Prediction using Machine Learning

## 🚀 Project Overview

This project focuses on predicting the **next-day Tesla (TSLA) stock closing price** using Machine Learning techniques and Time-Series based analysis.

The project uses historical Tesla stock market data, feature engineering techniques, technical indicators, and multiple regression models to forecast future stock prices.

A professional interactive dashboard was also developed using **Streamlit** for real-time prediction visualization and analysis.

---

# 🎯 Objectives

* Perform Exploratory Data Analysis (EDA) on TSLA stock data
* Create meaningful time-series features
* Build and evaluate Machine Learning models
* Compare multiple regression algorithms
* Optimize model performance using Hyperparameter Tuning
* Visualize predictions and feature importance
* Deploy the project using Streamlit

---

# 🧠 Machine Learning Models Used

| Model                   | Purpose                                 |
| ----------------------- | --------------------------------------- |
| Linear Regression       | Baseline prediction model               |
| Decision Tree Regressor | Non-linear pattern learning             |
| Random Forest Regressor | Ensemble learning for improved accuracy |

---

# 📊 Features Used

The following engineered features were used for prediction:

* Open Price
* High Price
* Low Price
* Close Price
* Volume
* Lag Features (`Lag_1`, `Lag_2`, `Lag_3`, `Lag_7`)
* Moving Averages (`MA_5`, `MA_10`, `MA_20`)
* Daily Return
* Volatility
* RSI (Relative Strength Index)
* MACD
* MACD Signal

---

# 🏗️ Project Structure

```bash
TSLA-Stock-Prediction/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── images/
│
├── models/
│   └── final_random_forest_model.pkl
│
├── notebooks/
│   └── tsla_stock_prediction.ipynb
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 📈 Exploratory Data Analysis (EDA)

The following analyses were performed:

* Stock Closing Price Trend
* Trading Volume Analysis
* Daily Return Analysis
* Moving Average Analysis
* Correlation Heatmap
* Distribution Analysis
* Outlier Detection

---

# ⚙️ Feature Engineering

Feature engineering was performed to improve model learning and prediction performance.

### Engineered Features:

* Lag Features
* Moving Averages
* Technical Indicators
* Volatility Metrics
* Daily Percentage Returns

---

# 🔥 Hyperparameter Tuning

`GridSearchCV` was used to optimize the Random Forest model using:

* `n_estimators`
* `max_depth`
* `min_samples_split`
* `min_samples_leaf`

---

# 📉 Model Evaluation Metrics

The models were evaluated using:

* MAE (Mean Absolute Error)
* MSE (Mean Squared Error)
* RMSE (Root Mean Squared Error)
* R² Score

---

# 🏆 Model Performance

| Model             | MAE  | RMSE  | R² Score |
| ----------------- | ---- | ----- | -------- |
| Linear Regression | 9.24 | 12.93 | 0.949    |
| Decision Tree     | 9.35 | 15.55 | 0.928    |
| Random Forest     | 8.07 | 13.70 | 0.944    |

### Best Performing Model:

✅ Random Forest Regressor

---

# 📌 Key Insights

* Historical stock prices strongly influence future prices
* Lag features and moving averages were highly important
* Random Forest handled stock market volatility effectively
* Technical indicators improved prediction capability

---

# 💻 Streamlit Dashboard Features

The Streamlit dashboard includes:

✅ Next-Day TSLA Price Prediction
✅ Interactive Visualizations
✅ Closing Price Trends
✅ Moving Average Analysis
✅ Feature Importance Graphs
✅ Actual vs Predicted Visualization
✅ Model Information Panel

---

# 🚀 How to Run the Project

## 1️⃣ Clone Repository

```bash
git clone https://github.com/ShreejaXDev/TSLA-Stock-Price-Prediction.git
```

---

## 2️⃣ Navigate to Project

```bash
cd TSLA-Stock-Price-Prediction
```

---

## 3️⃣ Create Virtual Environment

```bash
python -m venv venv
```

---

## 4️⃣ Activate Virtual Environment

### Windows

```bash
.\venv\Scripts\activate
```

---

## 5️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 6️⃣ Run Streamlit App

```bash
streamlit run app/streamlit_app.py
```

---

# 📦 Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* Streamlit
* Joblib
* Yahoo Finance API
* TA Library

---

# 📚 Concepts Covered

* Time Series Forecasting
* Regression Models
* Ensemble Learning
* Feature Engineering
* Hyperparameter Tuning
* Model Evaluation
* Data Visualization
* ML Deployment

---

# 🔮 Future Improvements

* Live Yahoo Finance Integration
* Candlestick Charts
* LSTM Deep Learning Model
* Buy/Sell Signal Generation
* Real-Time Prediction API
* Multi-Stock Prediction Support

---

# 👨‍💻 Author

**Shreeja Upadhyay**

B.Tech Student | Machine Learning Enthusiast

---

# ⭐ Conclusion

This project demonstrates a complete end-to-end Machine Learning workflow for stock market prediction, including:

* Data Collection
* EDA
* Feature Engineering
* Model Building
* Hyperparameter Tuning
* Model Deployment
* Dashboard Development

The project successfully predicts next-day TSLA stock prices using a tuned Random Forest Regressor and provides interactive visual analysis through Streamlit.

---
