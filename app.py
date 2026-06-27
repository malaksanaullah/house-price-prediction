import streamlit as st
import pickle
import numpy as np

# Title
st.title("House Price Prediction System")

st.write("Machine Learning Model Comparison")

# Model Selection
model_option = st.selectbox(
    "Select ML Model",
    (
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
        "Support Vector Regressor"
    )
)

# Load Selected Model
if model_option == "Linear Regression":
    model = pickle.load(
        open("linear_regression.pkl", "rb")
    )

elif model_option == "Decision Tree":
    model = pickle.load(
        open("decision_tree.pkl", "rb")
    )

elif model_option == "Random Forest":
    model = pickle.load(
        open("random_forest.pkl", "rb")
    )

else:
    model = pickle.load(
        open("support_vector_regressor.pkl", "rb")
    )

# Inputs
area = st.number_input(
    "Area (sq ft)",
    min_value=0
)

bedrooms = st.number_input(
    "Bedrooms",
    min_value=1,
    max_value=10
)

bathrooms = st.number_input(
    "Bathrooms",
    min_value=1,
    max_value=10
)

stories = st.number_input(
    "Stories",
    min_value=1,
    max_value=10
)

parking = st.number_input(
    "Parking",
    min_value=0,
    max_value=10
)

# Predict Button
if st.button("Predict Price"):

    features = np.array([
        [
            area,
            bedrooms,
            bathrooms,
            stories,
            parking
        ]
    ])

    prediction = model.predict(features)

    st.success(
        f"Predicted House Price: {prediction[0]:,.2f}"
    )

# Accuracy Section
st.subheader("Model Accuracy Comparison")

try:

    with open("accuracy.txt", "r") as f:
        accuracy_results = f.readlines()

    for result in accuracy_results:
        st.write(result)

except:
    st.warning("Train models first")