
import streamlit as st
import pandas as pd
import joblib

# Load both trained models
linear_model = joblib.load("linear_regression_model.pkl")
forest_model = joblib.load("house_price_model.pkl")

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")
st.write(
    "Predict house prices using Machine Learning."
)

st.divider()

# Select model
model_choice = st.selectbox(
    "Choose Prediction Algorithm",
    ["Random Forest", "Linear Regression"]
)

# House details
st.subheader("Enter House Details")

location = st.text_input(
    "Location",
    "Bangalore"
)

area = st.number_input(
    "Carpet Area (sq ft)",
    min_value=1.0,
    value=1000.0
)

bathroom = st.number_input(
    "Number of Bathrooms",
    min_value=0,
    value=2
)

balcony = st.number_input(
    "Number of Balconies",
    min_value=0,
    value=1
)

transaction = st.text_input(
    "Transaction",
    "New Property"
)

furnishing = st.text_input(
    "Furnishing",
    "Semi-Furnished"
)

ownership = st.text_input(
    "Ownership",
    "Freehold"
)

if st.button("Predict House Price"):

    if not location.strip():
        st.error("Please enter a location.")

    else:

        input_data = pd.DataFrame([{
            "location": location,
            "carpet_area_clean": area,
            "Bathroom": bathroom,
            "Balcony": balcony,
            "Transaction": transaction,
            "Furnishing": furnishing,
            "Ownership": ownership
        }])

        if model_choice == "Random Forest":
            prediction = forest_model.predict(input_data)[0]

        else:
            prediction = linear_model.predict(input_data)[0]

        st.success("Prediction completed!")

        st.subheader("Estimated House Price")

        st.title(f"₹ {prediction:,.2f}")

        st.caption(
            "This is an estimated price, not a guaranteed market value."
        )
