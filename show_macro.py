import sqlite3
import pandas as pd

conn = sqlite3.connect("loan_risk.db")
macro = pd.read_sql("SELECT * FROM macro_data LIMIT 5", conn)
print("\nColumns in macro_data table:")
print(macro.columns.tolist())
print("\nFirst few rows:")
print(macro.head())
conn.close()
