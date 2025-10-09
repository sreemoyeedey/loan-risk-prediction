import pandas as pd
import sqlite3
import wbdata
import datetime
import logging
import os

# ---------- CONFIG ----------
DB_NAME = "loan_risk.db"
LOAN_CSV = "loans.csv"

# World Bank indicators (GDP growth %, Inflation, Unemployment)
INDICATORS = {
    "NY.GDP.MKTP.KD.ZG": "gdp_growth",
    "FP.CPI.TOTL.ZG": "inflation",
    "SL.UEM.TOTL.ZS": "unemployment"
}
COUNTRY = "IN"  # India
START_DATE = datetime.datetime(2000, 1, 1)

# ---------- LOGGING ----------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ---------- EXTRACT ----------
def load_loans():
    if not os.path.exists(LOAN_CSV):
        logging.error(f"{LOAN_CSV} not found! Exiting...")
        exit(1)
    logging.info("Loading loan data...")
    loans = pd.read_csv(LOAN_CSV, low_memory=False)
    return loans

def load_macro():
    logging.info("Fetching macroeconomic data from World Bank...")
    data = wbdata.get_dataframe(INDICATORS, country=COUNTRY)
    data.reset_index(inplace=True)
    data.rename(columns={"date": "year"}, inplace=True)
    data["year"] = pd.to_datetime(data["year"]).dt.year
    data = data[data["year"] >= 2000]
    if data.empty:
        logging.warning("Macro data is empty!")
    return data

# ---------- TRANSFORM ----------
def clean_loans(df):
    logging.info("Cleaning loan data...")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    if "issue_d" in df.columns:
        df["issue_d"] = pd.to_datetime(df["issue_d"], errors="coerce")
    return df

def clean_macro(df):
    logging.info("Cleaning macro data...")
    df["year"] = pd.to_datetime(df["year"], format="%Y").dt.year
    return df

def merge_loan_macro(loans, macro):
    logging.info("Merging loans with macro data...")
    if "issue_d" not in loans.columns:
        logging.error("Loan data does not have 'issue_d' column! Cannot merge.")
        exit(1)
    loans["year"] = loans["issue_d"].dt.year
    df = loans.merge(macro, on="year", how="left")
    return df

def create_features_table(loans_macro):
    logging.info("Creating engineered features table...")
    # Example features
    loans_macro["income_to_loan"] = loans_macro["annual_inc"] / loans_macro["loan_amnt"]
    loans_macro["credit_utilization"] = loans_macro["funded_amnt"] / loans_macro["annual_inc"]
    loans_macro["installment_ratio"] = loans_macro["installment"] / loans_macro["annual_inc"]

    # Ensure 'default' exists
    if "default" not in loans_macro.columns:
        logging.error("'default' column missing in loan data! Exiting...")
        exit(1)

    # Select relevant columns
    feature_cols = ["income_to_loan", "credit_utilization", "installment_ratio",
                    "gdp_growth", "inflation", "unemployment", "default"]
    df_features = loans_macro[feature_cols]

    # Fill missing values
    for col in feature_cols:
        df_features[col] = df_features[col].fillna(df_features[col].median())

    # Store to SQLite
    conn = sqlite3.connect(DB_NAME)
    df_features.to_sql("features_engineered", conn, if_exists="replace", index=False)
    conn.close()
    logging.info(f"Engineered features saved to table 'features_engineered' in {DB_NAME}")

# ---------- LOAD ----------
def store_raw_data(loans, macro):
    logging.info("Storing raw data tables...")
    conn = sqlite3.connect(DB_NAME)
    loans.to_sql("loans_raw", conn, if_exists="replace", index=False)
    macro.to_sql("macro_data", conn, if_exists="replace", index=False)
    conn.close()
    logging.info("Raw data saved successfully.")

# ---------- MAIN ----------
def main():
    loans = load_loans()
    macro = load_macro()
    
    loans = clean_loans(loans)
    macro = clean_macro(macro)
    
    store_raw_data(loans, macro)

    loans_macro = merge_loan_macro(loans, macro)
    create_features_table(loans_macro)

    logging.info("ETL Completed successfully!")

if __name__ == "__main__":
    main()
