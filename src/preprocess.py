import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

# -------------------------------
# Load Dataset
# -------------------------------
data_path = "../data/raw/diabetes.csv"
df = pd.read_csv(data_path)

print("Dataset loaded successfully")
print(df.head())

# -------------------------------
# Basic Info
# -------------------------------
print("\nDataset Info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

# -------------------------------
# Replace 0 values with NaN
# (0 is invalid for medical features)
# -------------------------------
cols_with_zero = [
    'Glucose', 'BloodPressure',
    'SkinThickness', 'Insulin', 'BMI'
]

df[cols_with_zero] = df[cols_with_zero].replace(0, np.nan)

# -------------------------------
# Fill missing values with median
# -------------------------------
for col in cols_with_zero:
    df[col].fillna(df[col].median(), inplace=True)

print("\nMissing values after handling:")
print(df.isnull().sum())

# -------------------------------
# Split Features and Target
# -------------------------------
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# -------------------------------
# Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# Feature Scaling
# -------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------
# Save Clean Data
# -------------------------------
train_df = pd.DataFrame(X_train_scaled, columns=X.columns)
train_df['Outcome'] = y_train.values

test_df = pd.DataFrame(X_test_scaled, columns=X.columns)
test_df['Outcome'] = y_test.values

os.makedirs("../data/processed", exist_ok=True)

train_df.to_csv("../data/processed/train.csv", index=False)
test_df.to_csv("../data/processed/test.csv", index=False)

print("\nPreprocessing completed successfully!")
print("Processed files saved in data/processed/")
