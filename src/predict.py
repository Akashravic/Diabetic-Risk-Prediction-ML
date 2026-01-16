import joblib
import numpy as np
import os

# Paths
# BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# MODEL_PATH = os.path.join(BASE_DIR, "models", "saved", "rf_model.pkl")
# SCALER_PATH = os.path.join(BASE_DIR, "models", "saved", "rf_scaler.pkl")

# Load model and scaler
model = joblib.load("../models/saved/random_forest_model.pkl")
scaler = joblib.load("../models/saved/scaler.pkl")

# Feature order must match training data
FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

def predict_diabetes(input_data):
    """
    input_data: list or array of 8 features
    """
    input_array = np.array(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_array)

    probability = model.predict_proba(input_scaled)[0][1]
    prediction = int(probability >= 0.5)
    print("Raw_probability:", probability)
    return prediction, probability


if __name__ == "__main__":
    # Example patient input
    # sample_input = [2, 150, 72, 35, 0, 33.6, 0.627, 45]
    sample_input = [2, 100, 64, 23, 0, 29.7, 0.368, 21]

    pred, prob = predict_diabetes(sample_input)

    print("Diabetes Prediction:", "Positive" if pred == 1 else "Negative")
    print(f"Risk Probability: {prob:.2f}")
    
