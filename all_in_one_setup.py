import os
import sqlite3
import pandas as pd
import logging

# ------------------- CONFIG -------------------
DB_FILE = "loan_risk.db"
LOANS_CSV = "loans.csv"  # make sure this is in the same folder

# ------------------- LOGGING -------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ------------------- DELETE OLD DB -------------------
if os.path.exists(DB_FILE):
    os.remove(DB_FILE)
    logging.info(f"Deleted old database: {DB_FILE}")

# ------------------- CREATE NEW DB -------------------
conn = sqlite3.connect(DB_FILE)
logging.info(f"Created new database: {DB_FILE}")

# ------------------- LOAD LOANS CSV -------------------
try:
    loans = pd.read_csv(LOANS_CSV, low_memory=False)
    loans.to_sql("loans_raw", conn, if_exists="replace", index=False)
    logging.info(f"Loaded loans CSV: {len(loans)} rows")
except Exception as e:
    logging.error(f"Failed to load CSV: {e}")
    conn.close()
    exit(1)

# ------------------- CREATE MACRO TABLE -------------------
macro = pd.DataFrame({
    "year": [2010, 2011, 2012, 2013],
    "gdp_growth": [2.5, 1.8, 2.2, 2.0],
    "inflation": [1.5, 2.0, 1.8, 2.1],
    "unemployment": [9.6, 8.9, 8.1, 7.4]
})
macro.to_sql("macro_data", conn, if_exists="replace", index=False)
logging.info("Created macro_data table")

# ------------------- FEATURE ENGINEERING -------------------
def parse_percent(x):
    if pd.isna(x):
        return None
    try:
        if isinstance(x, str):
            x = x.strip().replace("%", "")
            if x == "":
                return None
        return float(x)
    except:
        return None

# Map default
def map_default_status(x):
    if pd.isna(x):
        return None
    s = str(x).lower()
    if any(k in s for k in ["charged off", "default", "late"]):
        return 1
    if any(k in s for k in ["fully paid", "paid", "current"]):
        return 0
    return None

loans_colmap = {
    "loan_amnt": "loan_amnt" if "loan_amnt" in loans.columns else loans.columns[0],
    "annual_inc": "annual_inc" if "annual_inc" in loans.columns else loans.columns[1],
    "revol_util": "revol_util" if "revol_util" in loans.columns else None,
    "installment": "installment" if "installment" in loans.columns else None,
    "loan_status": "loan_status" if "loan_status" in loans.columns else None,
    "id": "id" if "id" in loans.columns else "loan_id"
}

df = loans.copy()
# income_to_loan
df["income_to_loan"] = df[loans_colmap["annual_inc"]].astype(float) / (df[loans_colmap["loan_amnt"]].astype(float)+1)
# credit_utilization
if loans_colmap["revol_util"]:
    df["credit_utilization"] = df[loans_colmap["revol_util"]].apply(parse_percent)
else:
    df["credit_utilization"] = None
# installment_ratio
if loans_colmap["installment"]:
    df["installment_ratio"] = df[loans_colmap["installment"]].astype(float) / (df[loans_colmap["annual_inc"]].astype(float)/12 + 1)
else:
    df["installment_ratio"] = None
# default
if loans_colmap["loan_status"]:
    df["default"] = df[loans_colmap["loan_status"]].apply(map_default_status)
else:
    df["default"] = None
# year (dummy)
df["year"] = 2013

# merge macro
macro_cols = ["gdp_growth", "inflation", "unemployment"]
macro_df = pd.read_sql("SELECT * FROM macro_data", conn)
df = df.merge(macro_df, on="year", how="left")

# keep final columns
final_cols = [loans_colmap["id"], "income_to_loan", "credit_utilization", "installment_ratio", 
              "gdp_growth", "inflation", "unemployment", "default"]
df_final = df[final_cols]

# write features_engineered
df_final.to_sql("features_engineered", conn, if_exists="replace", index=False)
logging.info(f"Created features_engineered table: {len(df_final)} rows")

conn.close()
logging.info("Setup complete ✅")
