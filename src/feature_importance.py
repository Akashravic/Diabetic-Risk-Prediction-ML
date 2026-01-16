import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Load trained model
model = joblib.load("../models/saved/random_forest_model.pkl")

# Feature names (must match training data)
feature_names = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

# Get feature importance
importances = model.feature_importances_

# Create DataFrame
fi_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print(fi_df)


plt.figure(figsize=(8,5))
plt.barh(fi_df["Feature"], fi_df["Importance"])
plt.gca().invert_yaxis()
plt.xlabel("Importance Score")
plt.title("Feature Importance - Diabetes Prediction")
plt.tight_layout()
plt.show()
