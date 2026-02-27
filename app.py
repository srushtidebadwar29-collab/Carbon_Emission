import streamlit as st
import pandas as pd
import joblib

# Load model and encoders
model = joblib.load("carbon_model.pkl")
mlb_recycle = joblib.load("mlb_recycle.pkl")
mlb_cook = joblib.load("mlb_cook.pkl")

st.set_page_config(page_title="Carbon Emission Predictor", layout="wide")

st.title("🌍 Carbon Emission Predictor")
st.markdown("### Predict Your Household Carbon Footprint")

st.sidebar.header("Enter Your Lifestyle Details")

# -------- CATEGORICAL --------
body_type = st.sidebar.selectbox("Body Type", ["underweight", "normal", "overweight", "obese"])
sex = st.sidebar.selectbox("Sex", ["male", "female"])
diet = st.sidebar.selectbox("Diet", ["vegan", "vegetarian", "pescatarian", "omnivore"])
shower = st.sidebar.selectbox("How Often Shower", ["daily", "less frequently", "more frequently", "twice a day"])
heating = st.sidebar.selectbox("Heating Energy Source", ["coal", "natural gas", "wood", "electricity"])
transport = st.sidebar.selectbox("Transport", ["public", "private", "walk/bicycle"])
vehicle_type = st.sidebar.selectbox("Vehicle Type", ["petrol", "diesel", "hybrid", "lpg", "none"])

energy_efficiency = st.sidebar.selectbox("Energy efficiency", ["Yes", "No"])
social_activity = st.sidebar.selectbox("Social Activity", ["Low", "Medium", "High"])
waste_bag_size = st.sidebar.selectbox("Waste Bag Size", ["small", "medium", "large"])
air_travel = st.sidebar.selectbox("Frequency of Traveling by Air", ["never", "rarely", "frequently"])

# -------- NUMERICAL --------
grocery = st.sidebar.number_input("Monthly Grocery Bill", min_value=0.0)
vehicle_km = st.sidebar.number_input("Vehicle Monthly Distance Km", min_value=0.0)
tv_hours = st.sidebar.number_input("How Long TV PC Daily Hour", min_value=0.0)
internet_hours = st.sidebar.number_input("How Long Internet Daily Hour", min_value=0.0)
clothes = st.sidebar.number_input("How Many New Clothes Monthly", min_value=0)
waste_count = st.sidebar.number_input("Waste Bag Weekly Count", min_value=0)

# -------- MULTILABEL --------
recycling = st.sidebar.multiselect("Recycling", mlb_recycle.classes_)
cooking = st.sidebar.multiselect("Cooking With", mlb_cook.classes_)

# -------- PREDICTION --------
if st.button("Predict Carbon Emission"):

    # Encode multi-label columns
    recycle_encoded = mlb_recycle.transform([recycling])
    cook_encoded = mlb_cook.transform([cooking])

    recycle_df = pd.DataFrame(recycle_encoded, columns=mlb_recycle.classes_)
    cook_df = pd.DataFrame(cook_encoded, columns=mlb_cook.classes_)

    # Create main dataframe
    input_df = pd.DataFrame({
        "Body Type": [body_type],
        "Sex": [sex],
        "Diet": [diet],
        "How Often Shower": [shower],
        "Heating Energy Source": [heating],
        "Transport": [transport],
        "Vehicle Type": [vehicle_type],
        "Energy efficiency": [energy_efficiency],
        "Social Activity": [social_activity],
        "Waste Bag Size": [waste_bag_size],
        "Frequency of Traveling by Air": [air_travel],
        "Monthly Grocery Bill": [grocery],
        "Vehicle Monthly Distance Km": [vehicle_km],
        "How Long TV PC Daily Hour": [tv_hours],
        "How Long Internet Daily Hour": [internet_hours],
        "How Many New Clothes Monthly": [clothes],
        "Waste Bag Weekly Count": [waste_count]
    })

    # Combine all
    final_df = pd.concat([input_df, recycle_df, cook_df], axis=1)

    # Predict
    prediction = model.predict(final_df)

    st.success(f"Estimated Carbon Emission: {prediction[0]:.2f}")

    if prediction[0] < 1500:
        st.info("🌱 Low Carbon Footprint - Great Job!")
    elif prediction[0] < 3000:
        st.warning("⚠ Moderate Carbon Footprint")
    else:
        st.error("🚨 High Carbon Footprint - Consider Sustainable Choices")