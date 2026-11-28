
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("Loan Default Prediction New.joblib")

st.title("Bank Loan Default Prediction")
st.write(
    "Enter the applicant's information to predict loan default risk."
)

# Numerical inputs
revenue = st.number_input(
    "Revenue",
    min_value=0.0,
    value=50000.0
)

dti_n = st.number_input(
    "Debt-to-Income Ratio",
    min_value=0.0,
    value=15.0
)

loan_amnt = st.number_input(
    "Loan Amount",
    min_value=0,
    value=10000
)

fico_n = st.number_input(
    "FICO Score",
    min_value=300.0,
    max_value=850.0,
    value=700.0
)

# Categorical inputs
emp_length = st.selectbox(
    "Employment Length",
    [
        '10+ years', '4 years', '3 years', '6 years',
        'NI', '< 1 year', '2 years', '5 years',
        '9 years', '8 years', '1 year', '7 years'
    ]
)

home_ownership_n = st.selectbox(
    "Home Ownership",
    ['RENT', 'MORTGAGE', 'OWN', 'OTHER']
)

purpose = st.selectbox(
    "Loan Purpose",
    [
        'other', 'debt_consolidation', 'credit_card',
        'major_purchase', 'home_improvement', 'moving',
        'small_business', 'vacation', 'medical', 'car',
        'house', 'wedding', 'renewable_energy', 'educational'
    ]
)

# Prediction
if st.button("Predict Loan Default"):

    input_data = pd.DataFrame([{
        'revenue': revenue,
        'dti_n': dti_n,
        'loan_amnt': loan_amnt,
        'fico_n': fico_n,
        'emp_length': emp_length,
        'home_ownership_n': home_ownership_n,
        'purpose': purpose
    }])

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    if prediction == 1:
        st.error("Prediction: Loan Default")
    else:
        st.success("Prediction: Fully Paid")

    st.subheader("Prediction Probabilities")

    st.write(
        "Fully Paid Probability:",
        round(probabilities[0] * 100, 2),
        "%"
    )

    st.write(
        "Default Probability:",
        round(probabilities[1] * 100, 2),
        "%"
    )
