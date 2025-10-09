import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
import joblib
import logging

# Logging setup
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

DB_PATH = "loan_risk.db"
FEATURE_TABLE = "features_engineered"
MODEL_FILE = "loan_risk_model.pkl"

def load_data():
    logging.info(f"Loading features from {DB_PATH}:{FEATURE_TABLE} ...")
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(f"SELECT * FROM {FEATURE_TABLE}", conn)
    conn.close()
    logging.info(f"Data shape: {df.shape}")
    return df

def detect_target_column(df):
    for col in df.columns:
        if df[col].nunique() == 2:
            logging.info(f"Detected target column: '{col}'")
            return col
    raise ValueError("No suitable target column found for binary classification.")

def preprocess(df, target_col):
    logging.info("Preprocessing data...")

    # Drop rows with missing target
    df = df.dropna(subset=[target_col])

    # Drop irrelevant columns
    drop_cols = ['id', 'member_id', 'url', 'desc', 'title']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

    # Identify numeric and categorical columns
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target_col]
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

    logging.info(f"Numeric features: {numeric_cols}")
    logging.info(f"Categorical features: {categorical_cols}")

    # Impute missing numeric values
    imputer = SimpleImputer(strategy='median')
    X_numeric = imputer.fit_transform(df[numeric_cols])

    # Encode categorical columns
    if categorical_cols:
        ohe = OneHotEncoder(sparse=False, handle_unknown='ignore')
        X_cat = ohe.fit_transform(df[categorical_cols])
        feature_cols = numeric_cols + list(ohe.get_feature_names_out(categorical_cols))
        import numpy as np
        X = np.hstack([X_numeric, X_cat])
    else:
        X = X_numeric
        feature_cols = numeric_cols
        logging.info("No categorical columns found to encode.")

    y = df[target_col]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, imputer, numeric_cols, categorical_cols

def train():
    df = load_data()
    target_col = detect_target_column(df)
    X, y, scaler, imputer, numeric_cols, categorical_cols = preprocess(df, target_col)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    logging.info("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000, n_jobs=-1)
    model.fit(X_train, y_train)
    logging.info("Model training completed.")

    # Evaluate
    y_pred = model.predict(X_test)
    logging.info(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    logging.info(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

    # Save everything in one file
    joblib.dump({
        "model": model,
        "scaler": scaler,
        "imputer": imputer,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "target_col": target_col
    }, MODEL_FILE)
    logging.info(f"Model, scaler, and imputer saved to {MODEL_FILE}")

if __name__ == "__main__":
    train()
