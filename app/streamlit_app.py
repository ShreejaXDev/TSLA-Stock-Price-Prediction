
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# ======================================================
# PAGE CONFIGURATION
# ======================================================

st.set_page_config(
    page_title="TSLA Stock Prediction Dashboard",
    page_icon="📈",
    layout="wide"
)

# ======================================================
# LOAD DATASET & MODEL
# ======================================================

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

data_path = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "processed_TSLA.csv"
)

model_path = os.path.join(
    BASE_DIR,
    "models",
    "final_random_forest_model.pkl"
)

# Load dataset
df = pd.read_csv(data_path)

# Load trained model
model = joblib.load(model_path)

# ======================================================
# TITLE SECTION
# ======================================================

st.title("📈 TSLA Stock Price Prediction Dashboard")

st.markdown("""
This dashboard predicts the **next-day Tesla (TSLA) stock closing price**
using a **Random Forest Machine Learning model** trained on historical stock data,
technical indicators, lag features, and moving averages.
""")

st.markdown("---")

# ======================================================
# PREDICTION SECTION
# ======================================================

st.header("🚀 Next Day TSLA Price Prediction")

latest_data = df.iloc[-1]

input_data = np.array([[
    latest_data['Open'],
    latest_data['High'],
    latest_data['Low'],
    latest_data['Close'],
    latest_data['Volume'],
    latest_data['Lag_1'],
    latest_data['Lag_2'],
    latest_data['Lag_3'],
    latest_data['Lag_7'],
    latest_data['MA_5'],
    latest_data['MA_10'],
    latest_data['MA_20'],
    latest_data['Daily_Return'],
    latest_data['Volatility'],
    latest_data['RSI'],
    latest_data['MACD'],
    latest_data['MACD_Signal']
]])

col1, col2, col3 = st.columns(3)

with col2:

    if st.button("Predict Next Day TSLA Price 🚀"):

        prediction = model.predict(input_data)

        st.metric(
            label="Predicted Closing Price",
            value=f"₹{prediction[0]:.2f}"
        )

st.markdown("---")

# ======================================================
# DATASET PREVIEW
# ======================================================

st.header("📊 Dataset Preview")

st.dataframe(df.head())

st.markdown("---")

# ======================================================
# STOCK PRICE TREND
# ======================================================

st.header("📈 TSLA Closing Price Trend")

fig, ax = plt.subplots(figsize=(16, 6))

ax.plot(df['Close'], linewidth=2)

ax.set_title("TSLA Closing Price Trend")

ax.set_xlabel("Time")

ax.set_ylabel("Closing Price")

ax.grid(True)

st.pyplot(fig)

st.markdown("---")

# ======================================================
# MOVING AVERAGE ANALYSIS
# ======================================================

st.header("📉 Moving Average Analysis")

fig, ax = plt.subplots(figsize=(16, 6))

ax.plot(
    df['Close'],
    label='Close Price',
    linewidth=2
)

ax.plot(
    df['MA_5'],
    label='5-Day MA',
    linewidth=2
)

ax.plot(
    df['MA_20'],
    label='20-Day MA',
    linewidth=2
)

ax.set_title("Moving Average Analysis")

ax.set_xlabel("Time")

ax.set_ylabel("Price")

ax.legend()

ax.grid(True)

st.pyplot(fig)

st.markdown("---")

# ======================================================
# FEATURE IMPORTANCE
# ======================================================

st.header("🔥 Feature Importance Analysis")

importance = model.feature_importances_

feature_names = [
    'Open',
    'High',
    'Low',
    'Close',
    'Volume',
    'Lag_1',
    'Lag_2',
    'Lag_3',
    'Lag_7',
    'MA_5',
    'MA_10',
    'MA_20',
    'Daily_Return',
    'Volatility',
    'RSI',
    'MACD',
    'MACD_Signal'
]

feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

fig, ax = plt.subplots(figsize=(12, 7))

sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance,
    ax=ax
)

ax.set_title("Feature Importance - Random Forest")

ax.grid(True)

st.pyplot(fig)

st.markdown("---")

# ======================================================
# ACTUAL VS PREDICTED VISUALIZATION
# ======================================================

st.header("🎯 Actual vs Predicted Prices")

X_features = df[feature_names]

predictions = model.predict(X_features)

fig, ax = plt.subplots(figsize=(16, 7))

ax.plot(
    df['Target'].values[:200],
    label='Actual Prices',
    linewidth=2
)

ax.plot(
    predictions[:200],
    label='Predicted Prices',
    linewidth=2
)

ax.set_title("Actual vs Predicted TSLA Prices")

ax.set_xlabel("Time")

ax.set_ylabel("Price")

ax.legend()

ax.grid(True)

st.pyplot(fig)

st.markdown("---")

# ======================================================
# MODEL INFORMATION
# ======================================================

st.header("🤖 Model Information")

col1, col2 = st.columns(2)

with col1:

    st.info("""
    ### Model Used
    - Random Forest Regressor
    - Hyperparameter Tuned
    - Time-Series Based Training
    """)

with col2:

    st.info("""
    ### Features Used
    - Lag Features
    - Moving Averages
    - RSI Indicator
    - MACD Indicator
    - Volatility
    """)

st.markdown("---")

# ======================================================
# FOOTER
# ======================================================

st.markdown("""
<center>

Developed using Machine Learning, Streamlit, Scikit-Learn, and Yahoo Finance Data.

</center>
""", unsafe_allow_html=True)

