
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score

# 1. Load data
df = pd.read_csv("hour.csv")
df = df.sort_values(["dteday", "hr"])

# 2. Data preprocessing
df = df.drop(columns=[
    "instant", "dteday", "casual", "registered"
])

X = df.drop(columns=["cnt"])
y = df["cnt"]

# 3. Split data
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]
y_train = y.iloc[:split]
y_test = y.iloc[split:]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 4. Train model
print("Training model...")

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# 5. Evaluate model
y_pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", root_mean_squared_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))

# 6. Save model
joblib.dump(model, "bike_model.pkl")

print("Model training completed!")
print("Model saved successfully!")

# 7. Data visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.3)
plt.plot(
    [0, y_test.max()],
    [0, y_test.max()],
    "r--"
)
plt.xlabel("Actual Bike Rentals")
plt.ylabel("Predicted Bike Rentals")
plt.title("Actual vs Predicted")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=300)
plt.close()

# Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values()

plt.figure(figsize=(9, 6))
importance.plot(kind="barh")
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.close()

# Hourly Bike Demand
plt.figure(figsize=(10, 5))
df.groupby("hr")["cnt"].mean().plot(
    marker="o"
)
plt.xlabel("Hour")
plt.ylabel("Average Bike Rentals")
plt.title("Hourly Bike Demand")
plt.xticks(range(24))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("hourly_demand.png", dpi=300)
plt.close()

# Error Distribution
errors = y_test - y_pred

plt.figure(figsize=(8, 5))
sns.histplot(errors, bins=40, kde=True)
plt.axvline(0, color="red", linestyle="--")
plt.xlabel("Prediction Error")
plt.title("Error Distribution")
plt.tight_layout()
plt.savefig("error_distribution.png", dpi=300)
plt.close()

print("All charts saved successfully!")
