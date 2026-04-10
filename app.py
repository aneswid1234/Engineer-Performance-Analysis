import streamlit as st
import pandas as pd
import joblib
import numpy as np
import tensorflow as tf

# Konfigurasi Halaman
st.set_page_config(page_title="Project-Based Engineer Performance", layout="wide")

st.title("🏗️ Project-Based Engineer Performance Analysis")
st.write("Aplikasi Prediksi Performa Engineer")

# --- FUNGSI INPUT ---
def user_input_features():
    st.sidebar.header("Input Features")
    cert = st.sidebar.number_input("Certificates", 0, 100, 2)
    years_xp = st.sidebar.number_input("Years of Experience", 0, 50, 5)
    prox = st.sidebar.slider("Project Proximity", 0.0, 100.0, 15.0)
    risk = st.sidebar.slider("Violation Risk Index", 0.0, 1.0, 0.1)
    pcab = st.sidebar.number_input("Company PCAB Score", 0, 100, 80)
    salary = st.sidebar.slider("Salary Bracket", 1, 10, 5)
    punctuality = st.sidebar.slider("Punctuality Score", 0.0, 1.0, 0.9)
    burnout = st.sidebar.slider("Burnout Risk", 0.0, 1.0, 0.2)
    efficiency = st.sidebar.slider("Efficiency", 0.0, 1.0, 0.85)

    # Feature Engineering Otomatis
    exp_ratio = years_xp / (cert + 1)
    sal_exp_ratio = salary / (years_xp + 1)

    data = {
        'Certificates': cert,
        'Years of Experience': years_xp,
        'Project Proximity': prox,
        'Violation Risk Index': risk,
        'Company PCAB Score': pcab,
        'Salary Bracket': salary,
        'Experience_Ratio': exp_ratio,
        'Punctuality_Score': punctuality,
        'Burnout_Risk': burnout,
        'Salary_Experience_Ratio': sal_exp_ratio,
        'Efficiency': efficiency
    }
    return pd.DataFrame(data, index=[0])

df_input = user_input_features()

# --- PREDIKSI ---
st.markdown("---")
if st.button("📊 Jalankan Semua Analisis"):
    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)

    # 1. XGBoost Classification
    with col1:
        st.subheader("XGBoost (Optuna)")
        try:
            model_xgb = joblib.load("Models/best_xgb_optuna.pkl")
            scaler_xgb = joblib.load("Models/scaler.pkl")
            input_scaled = scaler_xgb.transform(df_input)
            res = model_xgb.predict(input_scaled)
            st.metric("Status", "Good" if res[0] == 1 else "Not Good")
        except Exception as e: st.error(f"XGB Error: {e}")

    # 2. Random Forest Regression
    with col2:
        st.subheader("Random Forest (Reg)")
        try:
            model_rf = joblib.load("Models/best_regression_model.pkl")
            scaler_rf = joblib.load("Models/scaler_regression.pkl")
            input_scaled = scaler_rf.transform(df_input)
            res = model_rf.predict(input_scaled)
            st.metric("Performance Score", f"{res[0]:.2f}")
        except Exception as e: st.error(f"RF Error: {e}")

    # 3. ANN Classification
    with col3:
        st.subheader("ANN (Classification)")
        try:
            model_ann_c = tf.keras.models.load_model("Models/best_ann_classification.h5")
            scaler_ann_c = joblib.load("Models/scaler_ann_class.pkl")
            input_scaled = scaler_ann_c.transform(df_input)
            res = model_ann_c.predict(input_scaled)
            prob = res[0][0]
            st.metric("Probabilitas Good", f"{prob:.2%}")
            st.progress(float(prob))
        except Exception as e: st.error(f"ANN Class Error: {e}")

    # 4. ANN Regression
    with col4:
        st.subheader("ANN (Regression)")
        try:
            model_ann_r = tf.keras.models.load_model("Models/best_ann_regression.h5")
            scaler_ann_r = joblib.load("Models/scaler_ann_reg.pkl")
            input_scaled = scaler_ann_r.transform(df_input)
            res = model_ann_r.predict(input_scaled)
            st.metric("Predicted Efficiency", f"{res[0][0]:.4f}")
        except Exception as e: st.error(f"ANN Reg Error: {e}")