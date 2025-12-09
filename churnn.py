import streamlit as st
import joblib
import pandas as pd
import numpy as np

# 1. LOAD MODEL
@st.cache_resource # Caches the model so it doesn't reload on every interaction
def load_prediction_model():
    try:
        return joblib.load('model.joblib')
    except FileNotFoundError:
        return None

model = load_prediction_model()

# 2. APP TITLE AND DESCRIPTION
st.title("💼 Salary Prediction Tool")
st.write("Enter your details below to estimate your potential salary.")

# 3. FORM WITH INPUTS & VALIDATION
# Using 'with st.form' batches inputs so the app doesn't reload on every keystroke
with st.form("prediction_form"):
    
    st.subheader("Candidate Information")
    
    # --- Input Fields ---
    name = st.text_input("Full Name")
    
    years_exp = st.number_input(
        "Years of Experience", 
        min_value=0.0, 
        max_value=50.0, 
        step=0.5,
        help="Enter total years of professional experience."
    )
    
    education = st.selectbox(
        "Education Level", 
        options=["High School", "Bachelor's", "Master's", "PhD"],
        index=1 # Default to Bachelor's
    )
    
    # Mapping education to numbers (matching how we trained the model)
    edu_map = {"High School": 0, "Bachelor's": 1, "Master's": 2, "PhD": 3}
    
    # --- Validation & Submit Button ---
    submitted = st.form_submit_button("Validate & Predict")

    if submitted:
        # --- Validation Logic ---
        errors = []
        
        if not name.strip():
            errors.append("❌ Name is required.")
        
        if years_exp == 0 and education == "PhD":
            errors.append("⚠️ Suspicious input: PhD with 0 years experience? Please verify.")

        # Display Errors if any
        if errors:
            for error in errors:
                st.error(error)
        else:
            # --- Prediction Logic (Only runs if validation passes) ---
            if model:
                # Prepare features
                edu_score = edu_map[education]
                features = pd.DataFrame({
                    'years_experience': [years_exp],
                    'education_level': [edu_score]
                })
                
                # Make prediction
                prediction = model.predict(features)[0]
                
                # Show Result
                st.success(f"✅ Validation Successful!")
                st.divider()
                st.metric(label="Predicted Annual Salary", value=f"${prediction:,.2f}")
                st.write(f"Based on {years_exp} years of experience and a {education} degree.")
            else:
                st.error("Model file not found. Please run 'train_model.py' first.")