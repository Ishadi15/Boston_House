import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import plotly.express as px

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "boston_house_prices_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "model.pkl"

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

# Load data and model
df = load_data()
model = load_model()

# App title
st.title("🏠 Boston Housing Price Predictor")
st.write("Predict `MEDV` (Median value of owner-occupied homes in $1000's) based on housing features.")

# Sidebar navigation
page = st.sidebar.selectbox("📌 Navigation", ["Home", "Data Exploration", "Predict"])

# Home page
if page == "Home":
    st.subheader("Dataset Overview")
    st.write(df.describe())

# Data exploration page
elif page == "Data Exploration":
    st.subheader("Explore the Dataset")
    col_x = st.selectbox("Select X-axis", df.columns, index=5)
    col_y = st.selectbox("Select Y-axis", df.columns, index=len(df.columns) - 1)
    fig = px.scatter(df, x=col_x, y=col_y, color="CHAS", title=f"{col_x} vs {col_y}")
    st.plotly_chart(fig)

# Prediction page
elif page == "Predict":
    st.subheader("Enter Feature Values for Prediction")
    inputs = {}
    for col in df.columns:
        if col != "MEDV":
            inputs[col] = st.number_input(col, value=float(df[col].mean()))
    
    if st.button("Predict"):
        X_new = pd.DataFrame([inputs])
        pred = model.predict(X_new)[0]
        st.success(f"🏡 Predicted MEDV: ${pred * 1000:,.2f}")
