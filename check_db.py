import sqlite3

# ---------- CONFIG ----------
DB_FILE = "loan_risk.db"

# Expected tables and their columns
EXPECTED_TABLES = {
    "loans_raw": ["loan_id", "issue_d", "amount", "term", "interest_rate", "grade"],
    "macro_data": ["year", "gdp_growth", "inflation", "unemployment"],
    "features_engineered": [
        "loan_id",
        "income_to_loan",
        "credit_utilization",
        "installment_ratio",
        "gdp_growth",
        "inflation",
        "unemployment",
        "default"
    ]
}

def check_database():
    """Check SQLite database for expected tables and columns"""
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()

        # Get all tables in the database
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        existing_tables = [t[0] for t in cursor.fetchall()]
        print("\nTables in database:", existing_tables)

        # Check each expected table
        for table_name, expected_cols in EXPECTED_TABLES.items():
            print(f"\nChecking table: '{table_name}'")

            if table_name not in existing_tables:
                print(f"   Table '{table_name}' NOT found in database!")
                continue  # Skip to next table

            # Get row count
            try:
                cursor.execute(f"SELECT COUNT(*) FROM {table_name};")
                row_count = cursor.fetchone()[0]
                print(f"   Row count: {row_count}")
            except Exception as e:
                print(f"   Failed to get row count: {e}")

            # Get columns and check missing ones
            try:
                cursor.execute(f"PRAGMA table_info({table_name});")
                existing_cols = [col[1] for col in cursor.fetchall()]
                print(f"  Columns: {existing_cols}")

                missing_cols = [col for col in expected_cols if col not in existing_cols]
                if missing_cols:
                    print(f"   Missing expected columns: {missing_cols}")
                else:
                    print("   All expected columns present")
            except Exception as e:
                print(f"   Failed to get columns: {e}")

    except sqlite3.Error as e:
        print(f"Database error: {e}")
    finally:
        if conn:
            conn.close()
            print("\nDatabase check completed.\n")

if __name__ == "__main__":
    check_database()
