import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

model = joblib.load("house_price_model.pkl")

st.title("🏠 House Price Prediction")
st.write("Predict house prices using Machine Learning.")

st.subheader("Enter House Details")

col1, col2 = st.columns(2)

with col1:
    crim = st.number_input("CRIM", min_value=0.0, value=0.1)
    zn = st.number_input("ZN", min_value=0.0, value=0.0)
    indus = st.number_input("INDUS", min_value=0.0, value=5.0)
    chas = st.selectbox("CHAS", [0, 1])
    nox = st.number_input("NOX", min_value=0.0, value=0.5)
    rm = st.number_input("RM", min_value=0.0, value=6.0)
    age = st.number_input("AGE", min_value=0.0, value=50.0)

with col2:
    dis = st.number_input("DIS", min_value=0.0, value=4.0)
    rad = st.number_input("RAD", min_value=0, value=4)
    tax = st.number_input("TAX", min_value=0, value=300)
    ptratio = st.number_input("PTRATIO", min_value=0.0, value=18.0)
    b = st.number_input("B", min_value=0.0, value=350.0)
    lstat = st.number_input("LSTAT", min_value=0.0, value=12.0)

if st.button("Predict House Price"):
    input_data = pd.DataFrame([{
        "CRIM": crim,
        "ZN": zn,
        "INDUS": indus,
        "CHAS": chas,
        "NOX": nox,
        "RM": rm,
        "AGE": age,
        "DIS": dis,
        "RAD": rad,
        "TAX": tax,
        "PTRATIO": ptratio,
        "B": b,
        "LSTAT": lstat
    }])

    prediction = model.predict(input_data)

    st.success(f"Predicted House Price: ${prediction[0]:.2f} thousand")