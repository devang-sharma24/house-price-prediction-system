"""
House Price Prediction System
Training script.

The script downloads the California Housing regression dataset through
scikit-learn, trains a Random Forest regression model, evaluates it, and
saves the trained model for the optional Streamlit app.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

print("Loading California Housing dataset...")
housing = fetch_california_housing(as_frame=True)

X = housing.data
y = housing.target

print(f"Dataset shape: {X.shape}")
print("Features:", list(X.columns))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model = RandomForestRegressor(
    n_estimators=150,
    random_state=42,
    n_jobs=-1
)

print("Training model...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n===== MODEL RESULTS =====")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")
print("Note: target values are measured in units of $100,000.")

joblib.dump(model, MODEL_DIR / "house_price_model.pkl")
joblib.dump(list(X.columns), MODEL_DIR / "feature_names.pkl")

print("\nModel saved to model/house_price_model.pkl")
