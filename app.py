import streamlit as st
import pandas as pd
import joblib

# --- 1. Load the Model and Scaler ---
@st.cache_resource
def load_artifacts():
    # Make sure these filenames match what you saved via joblib!
    model = joblib.load('diabetes_xgboost_model.pkl')
    scaler = joblib.load('diabetes_scaler.pkl')
    return model, scaler

model, scaler = load_artifacts()

# --- 2. Build the User Interface ---
st.title("🩺 Diabetes Risk Predictor")
st.markdown("Enter patient clinical data below to evaluate diabetes risk.")

# Layout: Split into two columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("Clinical Vitals")
    age = st.number_input("Age", min_value=0, max_value=120, value=45)
    bmi = st.number_input("BMI", min_value=10.0, max_value=80.0, value=25.0)
    hba1c = st.number_input("HbA1c Level (%)", min_value=3.0, max_value=15.0, value=5.5, step=0.1)
    blood_glucose = st.number_input("Blood Glucose Level (mg/dL)", min_value=50, max_value=350, value=100)

with col2:
    st.subheader("Medical History")
    hypertension = st.selectbox("Hypertension", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    heart_disease = st.selectbox("Heart Disease", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    smoking_former = st.selectbox("Former Smoker?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

# --- 3. Process Input and Predict ---
if st.button("Predict Diabetes Risk", type="primary"):
    
    # Create the input dictionary with the EXACT 7 final features
    input_data = {
        'age': age,
        'hypertension': hypertension,
        'heart_disease': heart_disease,
        'bmi': bmi,
        'HbA1c_level': hba1c,
        'blood_glucose_level': blood_glucose,
        'smoking_history_former': smoking_former
    }
    
    df_input = pd.DataFrame([input_data])
    
    # Scale ONLY the continuous columns
    continuous_cols = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
    df_input[continuous_cols] = scaler.transform(df_input[continuous_cols])
    
    # Ensure column order perfectly matches the training data
    expected_cols = ['age', 'hypertension', 'heart_disease', 'bmi', 'HbA1c_level', 'blood_glucose_level', 'smoking_history_former']
    df_input = df_input[expected_cols]
    
    # Generate Prediction
    prediction = model.predict(df_input)[0]
    probability = model.predict_proba(df_input)[0][1]
    
    # Display Results
    st.markdown("---")
    st.subheader("Prediction Results")
    
    if prediction == 1:
        st.error(f" **High Risk of Diabetes detected.**")
        st.write(f"Model Confidence / Probability: **{probability:.1%}**")
    else:
        st.success(f" **Low Risk. No Diabetes detected.**")
        st.write(f"Model Confidence / Probability: **{probability:.1%}**")