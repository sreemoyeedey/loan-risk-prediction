# feature_engineering.py
import os
import sqlite3
import pandas as pd
import logging

DB_FILE = "loan_risk.db"
LOANS_CSV = "loans.csv"         # change if your raw file has a different name
MACRO_CSV = "macro_data.csv"    # fetched from fetch_macro.py

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def parse_percent(x):
    """Convert percentage strings like '42.5%' to float."""
    try:
        if pd.isna(x):
            return None
        if isinstance(x, str):
            x = x.replace("%", "").strip()
        return float(x)
    except:
        return None


def map_default_status(x):
    """Map loan status text → binary default indicator."""
    if pd.isna(x):
        return None
    s = str(x).lower()
    if any(k in s for k in ["charged off", "default", "late"]):
        return 1
    if any(k in s for k in ["fully paid", "paid", "current"]):
        return 0
    return None


def engineer_features():
    logging.info(" Loading raw loan data...")
    df = pd.read_csv(LOANS_CSV, low_memory=False)

    logging.info(" Engineering borrower features...")
    df["income_to_loan"] = df["annual_inc"].astype(float) / (df["loan_amnt"].astype(float) + 1)
    df["credit_utilization"] = df["revol_util"].apply(parse_percent)
    df["installment_ratio"] = df["installment"].astype(float) / (df["annual_inc"].astype(float) / 12 + 1)

    # Target variable
    df["default"] = df["loan_status"].apply(map_default_status)

    # Extract year from issue date
    df["issue_d"] = pd.to_datetime(df["issue_d"], errors="coerce")
    df["year"] = df["issue_d"].dt.year

    # Load macro data
    logging.info(" Loading macroeconomic data...")
    macro = pd.read_csv(MACRO_CSV)

    # Merge borrower + macro
    df = df.merge(macro, on="year", how="left")

    # Final columns
    final_cols = [
        "id",
        "income_to_loan",
        "credit_utilization",
        "installment_ratio",
        "gdp_growth",
        "inflation",
        "unemployment",
        "default"
    ]
    df_final = df[final_cols]

    # Save to DB
    logging.info(" Saving features to SQLite...")
    if os.path.exists(DB_FILE):
        os.remove(DB_FILE)
        logging.info(f"Deleted old DB: {DB_FILE}")

    conn = sqlite3.connect(DB_FILE)
    df_final.to_sql("features_engineered", conn, if_exists="replace", index=False)
    conn.close()

    logging.info(f"Feature engineering complete. {len(df_final)} rows saved.")


if __name__ == "__main__":
    engineer_features()
