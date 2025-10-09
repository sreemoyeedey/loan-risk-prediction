# create_db.py
import os
import sqlite3
import pandas as pd
import logging

DB_FILE = "loan_risk.db"
LOANS_CSV = "loans.csv"  # place your dataset here

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Reset DB
if os.path.exists(DB_FILE):
    os.remove(DB_FILE)
    logging.info("Deleted old database")

conn = sqlite3.connect(DB_FILE)
logging.info("Created new database")

# Load CSV
loans = pd.read_csv(LOANS_CSV, low_memory=False)
loans.to_sql("loans_raw", conn, if_exists="replace", index=False)
logging.info(f"Loaded loans: {len(loans)} rows")

# Create dummy macroeconomic table
macro = pd.DataFrame({
    "year": [2010, 2011, 2012, 2013],
    "gdp_growth": [2.5, 1.8, 2.2, 2.0],
    "inflation": [1.5, 2.0, 1.8, 2.1],
    "unemployment": [9.6, 8.9, 8.1, 7.4]
})
macro.to_sql("macro_data", conn, if_exists="replace", index=False)
logging.info("Created macro_data")

# --- Feature Engineering ---
def parse_percent(x):
    try:
        if pd.isna(x):
            return None
        if isinstance(x, str):
            return float(x.replace("%", "").strip())
        return float(x)
    except:
        return None

def map_default_status(x):
    if pd.isna(x): return None
    s = str(x).lower()
    if any(k in s for k in ["charged off", "default", "late"]): return 1
    if any(k in s for k in ["fully paid", "paid", "current"]): return 0
    return None

df = loans.copy()

# Basic engineered features
df["income_to_loan"] = df.get("annual_inc", 0).astype(float) / (df.get("loan_amnt", 1).astype(float) + 1)
df["credit_utilization"] = df.get("revol_util", "").apply(parse_percent)
df["installment_ratio"] = df.get("installment", 0).astype(float) / (df.get("annual_inc", 1).astype(float)/12 + 1)
df["default"] = df.get("loan_status", "").apply(map_default_status)
df["year"] = 2013  # dummy year for macro merge

# Merge macro data
df = df.merge(macro, on="year", how="left")

# Keep useful cols
id_col = "id" if "id" in df.columns else "loan_id"
final_cols = [id_col, "income_to_loan", "credit_utilization", "installment_ratio",
              "gdp_growth", "inflation", "unemployment", "default"]
df_final = df[final_cols]

df_final.to_sql("features_engineered", conn, if_exists="replace", index=False)
logging.info(f"Created features_engineered: {len(df_final)} rows")

conn.close()
logging.info("Setup complete ✅")
