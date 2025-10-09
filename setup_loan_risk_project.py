# setup_loan_risk_project.py
import pandas as pd
import numpy as np
import sqlite3
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
from fetch_macro import fetch_macro
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# --- Step 1: Load loans.csv ---
logging.info("Loading loans.csv...")
loans_df = pd.read_csv("loans.csv")

# Ensure IDs are integer
loans_df['id'] = loans_df['id'].astype(int)

# --- Step 2: Load macro data ---
try:
    macro_df = pd.read_csv("macro_data.csv")
    logging.info("Loaded macro_data.csv")
except FileNotFoundError:
    logging.info("Fetching macro data from World Bank API...")
    macro_df = fetch_macro()
    macro_df.to_csv("macro_data.csv", index=False)

# --- Step 3: Feature engineering ---
logging.info("Engineering features...")
loans_df['income_to_loan'] = loans_df['annual_inc'] / loans_df['loan_amnt']
loans_df['credit_utilization'] = loans_df['revol_bal'] / loans_df['total_acc'].replace(0, 1)
loans_df['installment_ratio'] = loans_df['installment'] / loans_df['loan_amnt']

# Merge macro data by year
loans_df['issue_d'] = pd.to_datetime(loans_df['issue_d'], errors='coerce')
loans_df['year'] = loans_df['issue_d'].dt.year
loans_df = loans_df.merge(macro_df, how='left', left_on='year', right_on='year')

# Keep only necessary columns
features = ['id', 'income_to_loan', 'credit_utilization', 'installment_ratio',
            'gdp_growth', 'inflation', 'unemployment', 'default']
df_final = loans_df[features]

# Fill missing numeric values
for col in ['income_to_loan','credit_utilization','installment_ratio','gdp_growth','inflation','unemployment']:
    df_final[col] = df_final[col].fillna(df_final[col].median())

# --- Step 4: Save to SQLite ---
logging.info("Saving features to loan_risk.db...")
conn = sqlite3.connect("loan_risk.db")
df_final.to_sql("features_engineered", conn, if_exists="replace", index=False)
conn.close()

# --- Step 5: Train Logistic Regression model ---
logging.info("Training Logistic Regression model...")
X = df_final.drop(columns=['id', 'default'])
y = df_final['default']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
logging.info(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
logging.info(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

# Save model + scaler + column info
joblib.dump({
    "model": model,
    "scaler": scaler,
    "numeric_cols": X.columns.tolist(),
    "target_col": 'default'
}, "loan_risk_model.pkl")

logging.info("Model saved as loan_risk_model.pkl")
logging.info("Project setup complete! You can now run app.py")
