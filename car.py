import streamlit as st
import pickle
import numpy as np

# Load the trained model bundle
model_filename = r"C:\Users\Sonu\OneDrive\Desktop\REGRESSION\Simple_linear_regression_model.pkl"
with open(model_filename, "rb") as file:
    model_bundle = pickle.load(file)

# Extract items from bundle
regression_model = model_bundle['model']
x_scaler = model_bundle['x_scaler']
y_scaler = model_bundle['y_scaler']
feature_names = model_bundle['feature_names']

# Streamlit UI
st.title("🚗 Car MPG Prediction App")
st.write("Enter car details below to predict its MPG (Miles Per Gallon).")

# User inputs
cylinders = st.number_input("Cylinders", min_value=3, max_value=12, step=1, value=4)
displacement = st.number_input("Displacement (cu in)", min_value=50.0, max_value=500.0, step=1.0, value=150.0)
horsepower = st.number_input("Horsepower", min_value=40.0, max_value=300.0, step=1.0, value=90.0)
weight = st.number_input("Weight (lbs)", min_value=1500.0, max_value=6000.0, step=50.0, value=2500.0)
acceleration = st.number_input("Acceleration (0-60 mph sec)", min_value=5.0, max_value=30.0, step=0.1, value=15.0)
model_year = st.number_input("Model Year", min_value=70, max_value=82, step=1, value=76)
car_type = st.number_input("Car Type (0/1)", min_value=0, max_value=1, step=1, value=0)
origin = st.selectbox("Origin", ["america", "europe", "asia"])

# Encode origin (same as one-hot encoding in training)
origin_america, origin_europe, origin_asia = 0, 0, 0
if origin == "america":
    origin_america = 1
elif origin == "europe":
    origin_europe = 1
else:
    origin_asia = 1

# Prepare input data
input_data = np.array([[cylinders, displacement, horsepower, weight,
                        acceleration, model_year, car_type,
                        origin_america, origin_europe, origin_asia]])

# Apply scaling
input_scaled = x_scaler.transform(input_data)

if st.button("Predict MPG"):
    prediction_scaled = regression_model.predict(input_scaled)  # shape (1,) or (1, 1)
    # Ensure 2D shape for inverse_transform
    prediction_actual = y_scaler.inverse_transform(prediction_scaled.reshape(-1, 1))

    st.success(f"✅ Predicted MPG: {prediction_actual[0][0]:.2f}")

