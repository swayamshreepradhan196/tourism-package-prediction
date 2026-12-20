import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Set page title and layout config
st.set_page_config(
    page_title="Tourism Package Purchase Prediction",
    page_icon="✈️",
    layout="centered"
)

# Load the pre-trained model
@st.cache_resource
def load_model():
    # Looks for model in the repository structure path
    model_path = "best_gb_model.pkl"
    if not os.path.exists(model_path):
        model_path = "deployment/best_gb_model.pkl"
    return joblib.load(model_path)

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading the model file. Please ensure 'best_gb_model.pkl' exists. Error: {e}")
    st.stop()

# Header & descriptive copy
st.title("✈️ Tourism Package Purchase Prediction")
st.markdown("""
Use this app to evaluate if a prospective lead is likely to purchase a wellness/tourism package.
Input the lead's profile details below to compute real-time package take-up probabilities.
""")

# Define the input layout using Streamlit columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("Personal Profile")
    age = st.slider("Age", min_value=18, max_value=80, value=35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    monthly_income = st.number_input("Monthly Income (INR)", min_value=1000, max_value=150000, value=25000)
    own_car = st.checkbox("Owns a Car", value=True)

with col2:
    st.subheader("Engagement Profile")
    typeof_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    duration_pitch = st.slider("Duration of Pitch (minutes)", min_value=1, max_value=60, value=15)
    num_followups = st.slider("Number of Follow-ups", min_value=1, max_value=10, value=4)
    pitch_satisfaction = st.slider("Pitch Satisfaction Score", min_value=1, max_value=5, value=3)
    preferred_property = st.selectbox("Preferred Property Rating (Stars)", [3.0, 4.0, 5.0])
    num_trips = st.number_input("Number of Trips Taken", min_value=1, max_value=30, value=3)
    passport = st.checkbox("Has a Passport", value=False)
    num_persons_visiting = st.slider("Number of Persons Visiting", min_value=1, max_value=6, value=2)
    num_children_visiting = st.slider("Number of Children Visiting", min_value=0, max_value=4, value=1)
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    product_pitched = st.selectbox("Product Pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])

# Helper function to construct aligned features matching training pipeline
def compile_features():
    features = {
        'Age': float(age),
        'CityTier': int(city_tier),
        'DurationOfPitch': float(duration_pitch),
        'NumberOfPersonVisiting': int(num_persons_visiting),
        'NumberOfFollowups': float(num_followups),
        'PreferredPropertyStar': float(preferred_property),
        'NumberOfTrips': float(num_trips),
        'Passport': int(1 if passport else 0),
        'PitchSatisfactionScore': int(pitch_satisfaction),
        'OwnCar': int(1 if own_car else 0),
        'NumberOfChildrenVisiting': float(num_children_visiting),
        'MonthlyIncome': float(monthly_income),
        'Self Enquiry': bool(typeof_contact == "Self Enquiry"),
        'Large Business': bool(occupation == "Large Business"),
        'Salaried': bool(occupation == "Salaried"),
        'Small Business': bool(occupation == "Small Business"),
        'Male': bool(gender == "Male"),
        'Deluxe': bool(product_pitched == "Deluxe"),
        'King': bool(product_pitched == "King"),
        'Standard': bool(product_pitched == "Standard"),
        'Super Deluxe': bool(product_pitched == "Super Deluxe"),
        'Married': bool(marital_status == "Married"),
        'Single': bool(marital_status == "Single"),
        'Executive': bool(designation == "Executive"),
        'Manager': bool(designation == "Manager"),
        'Senior Manager': bool(designation == "Senior Manager"),
        'VP': bool(designation == "VP"),
    }
    return pd.DataFrame([features])

# Inference button
st.markdown("--- ")
if st.button("⚡ Calculate Package Purchase Propensity", use_container_width=True):
    input_df = compile_features()
    
    # Generate predictions using final model object
    prob = model.predict_proba(input_df)[0][1]
    prediction = model.predict(input_df)[0]

    # Output metric styling based on prediction outcome
    st.markdown("### Prediction Result")

    if prediction == 1:
        st.success(f"🔥 **Highly Likely to Purchase!** Estimated conversion chance: **{prob * 100:.1f}%**")
    else:
        st.info(f"⚠️ **Unlikely to Purchase.** Estimated conversion chance: **{prob * 100:.1f}%**")

    st.progress(float(prob))
