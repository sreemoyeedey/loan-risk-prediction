import sqlite3
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, render_template

# Flask app
app = Flask(__name__)

# Load trained model/scaler/metadata
MODEL_FILE = "loan_risk_model.pkl"
model_data = joblib.load(MODEL_FILE)
model = model_data["model"]
scaler = model_data["scaler"]
numeric_cols = model_data["numeric_cols"]
categorical_cols = model_data["categorical_cols"]
target_col = model_data["target_col"]

DB_PATH = "loan_risk.db"
FEATURE_TABLE = "features_engineered"


def get_features_for_loan(loan_id):
    """Fetch loan features for a given loan_id from the database."""
    conn = sqlite3.connect(DB_PATH)
    query = f"SELECT * FROM {FEATURE_TABLE} WHERE id = ? LIMIT 1"
    df = pd.read_sql_query(query, conn, params=(loan_id,))
    conn.close()
    if df.empty:
        return None
    return df


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        loan_id = request.form["loan_id"].strip()
        df = get_features_for_loan(loan_id)

        if df is None:
            return render_template("index.html", error=f"No loan found for ID {loan_id}")

        # Drop irrelevant columns
        drop_cols = ["id", "member_id", "url", "desc", "title"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

        # Handle numeric + categorical columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

        if categorical_cols:
            df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

        # Align columns with training features
        X = df.reindex(columns=numeric_cols + list(df.columns.difference([target_col] + numeric_cols)),
                       fill_value=0)

        # Scale
        X_scaled = scaler.transform(X)

        # Predict
        prob = model.predict_proba(X_scaled)[0][1]
        prediction_label = "Default" if prob >= 0.5 else "No Default"

        # Prepare features dict for display
        features_dict = {col: float(df[col].iloc[0]) for col in X.columns if col in df}

        return render_template(
            "index.html",
            loan_id=loan_id,
            prediction=prediction_label,
            probability=round(prob * 100, 2),
            features=features_dict
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
