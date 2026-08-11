"""
Single-file version of the House Price Prediction System.

This is the easiest file to demonstrate during a viva.
"""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

housing = fetch_california_housing(as_frame=True)
X, y = housing.data, housing.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model = RandomForestRegressor(
    n_estimators=150, random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("House Price Prediction System")
print("-" * 40)
print(f"MAE  : {mean_absolute_error(y_test, pred):.4f}")
print(f"RMSE : {np.sqrt(mean_squared_error(y_test, pred)):.4f}")
print(f"R²   : {r2_score(y_test, pred):.4f}")
print("Target unit: $100,000")

# Example prediction using the first test record
example = X_test.iloc[[0]]
example_prediction = model.predict(example)[0]
print(f"\nExample predicted value: ${example_prediction * 100000:,.0f}")
