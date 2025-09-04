import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("xgb_airbnb_model.pkl")

model = load_model()

st.title("🏠 Airbnb Price Prediction")
st.write("Enter property details to predict nightly price")

# --- Input fields ---
col1, col2 = st.columns(2)

with col1:
    room_type = st.selectbox("Room Type", ["Entire home/apt", "Private room", "Shared room", "Hotel room"])
    property_type = st.selectbox("Property Type", ["Apartment", "House", "Condominium", "Loft", "Other"])
    district = st.text_input("District", "Mitte")
    city = st.text_input("City", "Berlin")
    accommodates = st.number_input("Accommodates", 1, 16, 2)
    bedrooms = st.number_input("Bedrooms", 0, 10, 1)

with col2:
    latitude = st.number_input("Latitude", value=52.52)
    longitude = st.number_input("Longitude", value=13.40)
    minimum_nights = st.number_input("Minimum Nights", 1, 365, 2)
    maximum_nights = st.number_input("Maximum Nights", 1, 365, 30)
    review_scores_rating = st.slider("Review Score (Rating)", 0, 100, 80)
    instant_bookable = st.selectbox("Instant Bookable", ["t", "f"])

# --- Make prediction ---
if st.button("Predict Price"):
    input_df = pd.DataFrame([{
        "room_type": room_type,
        "property_type": property_type,
        "district": district,
        "city": city,
        "accommodates": accommodates,
        "bedrooms": bedrooms,
        "latitude": latitude,
        "longitude": longitude,
        "minimum_nights": minimum_nights,
        "maximum_nights": maximum_nights,
        "review_scores_rating": review_scores_rating,
        "instant_bookable": instant_bookable
    }])

    # Predict (model was trained on log(price))
    pred_log = model.predict(input_df)[0]
    pred_price = np.expm1(pred_log)  # convert back

    st.success(f"💰 Estimated Price: **${pred_price:.2f} per night**")
