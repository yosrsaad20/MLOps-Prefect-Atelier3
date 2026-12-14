
import requests
import streamlit as st

API_URL = "http://api:8000/predict"

st.set_page_config(
    page_title="Iris ML Predictor",
    page_icon="🌸",
    layout="centered",
)

st.title("🌸 Iris Flower Predictor")
st.write(
    "Enter the flower measurements below "
    "to predict its species using our Machine Learning model."
)

st.divider()

st.subheader("Flower measurements")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input(
        "Sepal length (cm)",
        min_value=0.1,
        max_value=10.0,
        value=5.1,
        step=0.1,
    )

    petal_length = st.number_input(
        "Petal length (cm)",
        min_value=0.1,
        max_value=10.0,
        value=1.4,
        step=0.1,
    )

with col2:
    sepal_width = st.number_input(
        "Sepal width (cm)",
        min_value=0.1,
        max_value=10.0,
        value=3.5,
        step=0.1,
    )

    petal_width = st.number_input(
        "Petal width (cm)",
        min_value=0.1,
        max_value=10.0,
        value=0.2,
        step=0.1,
    )

if st.button("Predict flower species", type="primary"):
    payload = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width,
    }

    try:
        response = requests.post(
            API_URL,
            json=payload,
            timeout=10,
        )
        response.raise_for_status()

        prediction = response.json()["prediction"]

        species = {
            0: "Iris Setosa",
            1: "Iris Versicolor",
            2: "Iris Virginica",
        }

        st.success("Prediction completed successfully!")
        st.metric(
            "Predicted species",
            species.get(prediction, f"Class {prediction}"),
        )

    except requests.exceptions.RequestException as error:
        st.error(f"API connection failed: {error}")

st.divider()
st.caption("Powered by FastAPI, Scikit-learn and Streamlit.")
