import streamlit as st
import pandas as pd
import joblib

# Load saved model, scaler, and expected columns
model = joblib.load("knn_heart_model.pkl")
scaler = joblib.load("scaler_heart_disease.pkl")
expected_columns = joblib.load("feature_columns_heart_disease.pkl")

st.title("Heart Disease Prediction by Amjad ")
st.markdown("Provide the following details to check your heart disease risk:")

# Create two columns for better layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Personal Information")
    age = st.slider("Age", 18, 100, 65)
    sex = st.selectbox("Sex", ["M", "F"])
    
    st.subheader("Vital Signs")
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 180)
    cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 350)
    max_hr = st.slider("Max Heart Rate", 60, 220, 100)

with col2:
    st.subheader("Medical Test Results")
    chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA"])
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1], index=1)
    resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST"])
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"], index=1)
    oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 4.2, step=0.1)
    st_slope = st.selectbox("ST Slope", ["Up", "Flat"], index=1)

# Debug information in sidebar
st.sidebar.title("Debug Info")
if st.sidebar.checkbox("Show Debug Information"):
    st.sidebar.write("Expected columns:", len(expected_columns))
    st.sidebar.write("First 5 columns:", expected_columns[:5])

# When Predict is clicked
if st.button("Predict", type="primary"):

    try:
        # Create a base dictionary with all zeros first
        input_dict = {col: 0 for col in expected_columns}
        
        # Update with the actual values
        input_dict.update({
            'Age': age,
            'RestingBP': resting_bp,
            'Cholesterol': cholesterol,
            'FastingBS': fasting_bs,
            'MaxHR': max_hr,
            'Oldpeak': oldpeak,
            'Sex_' + sex: 1,
            'ChestPainType_' + chest_pain: 1,
            'RestingECG_' + resting_ecg: 1,
            'ExerciseAngina_' + exercise_angina: 1,
            'ST_Slope_' + st_slope: 1
        })

        # Create input dataframe with correct column order
        input_df = pd.DataFrame([input_dict])[expected_columns]

        # Show input summary if debug is enabled
        if st.sidebar.checkbox("Show Input Data"):
            st.write("### Input Data Summary")
            # Show only non-zero values for clarity
            non_zero_data = {k: v for k, v in input_dict.items() if v != 0}
            st.json(non_zero_data)

        # Scale the input
        scaled_input = scaler.transform(input_df)

        # Make prediction
        prediction = model.predict(scaled_input)[0]
        probability = model.predict_proba(scaled_input)[0]
        
        # Get confidence for positive class (heart disease)
        confidence = probability[1] * 100 if len(probability) > 1 else probability[0] * 100

        # Show result
        st.markdown("---")
        st.subheader("Prediction Results")
        
        if prediction == 1:
            st.error("⚠️ High Risk of Heart Disease")
        else:
            st.success("✅ Low Risk of Heart Disease")
        
        # Show confidence level
        st.metric("Confidence Level", f"{confidence:.1f}%")
        
        # Show probability scores
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Probability Scores:**")
            if len(probability) > 1:
                st.write(f"No Disease: {probability[0]:.3f}")
                st.write(f"Has Disease: {probability[1]:.3f}")
            else:
                st.write(f"Probability: {probability[0]:.3f}")
        
        with col2:
            # Risk level indicator
            if confidence >= 70:
                risk_level = "🔴 High Risk"
            elif confidence >= 40:
                risk_level = "🟡 Medium Risk"
            else:
                risk_level = "🟢 Low Risk"
            st.write(f"**Risk Level:** {risk_level}")

        # Medical advice
        st.markdown("---")
        if prediction == 1:
            st.warning("""
            **Recommendation:** 
            Please consult with a healthcare professional for proper evaluation and advice.
            """)
        else:
            st.info("""
            **Recommendation:** 
            Continue maintaining a healthy lifestyle with regular check-ups.
            """)

    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        
        # Show debug info on error
        st.write("### Debug Information")
        st.write("Error details:", str(e))
        st.write("Input data sample:", {k: v for k, v in input_dict.items() if v != 0} if 'input_dict' in locals() else "No input data")