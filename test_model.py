import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load the trained model
model = joblib.load("model.pkl")

# Example: create sample data
# Replace these numbers with realistic sample data
sample_data = pd.DataFrame({
    "income_to_loan": [0.3, 0.5],
    "credit_utilization": [0.6, 0.2],
    "installment_ratio": [0.1, 0.15],
    "gdp_growth": [0.04, 0.03],
    "inflation": [0.05, 0.04],
    "unemployment": [0.06, 0.07]
})

# Scale features (same as training)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(sample_data)

# Make predictions
y_pred = model.predict(X_scaled)
y_prob = model.predict_proba(X_scaled)[:, 1]

print("Predicted classes:", y_pred)
print("Predicted probabilities:", y_prob)
