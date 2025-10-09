import wbdata
import pandas as pd

# Indicators: GDP growth, inflation, unemployment
INDICATORS = {
    "NY.GDP.MKTP.KD.ZG": "gdp_growth",       # GDP growth (annual %)
    "FP.CPI.TOTL.ZG": "inflation",           # Inflation, consumer prices (annual %)
    "SL.UEM.TOTL.ZS": "unemployment"         # Unemployment (% of total labor force)
}

def fetch_macro(country="IN", start_year=2015, end_year=2023):
    # Fetch full dataset (no date filter here, old wbdata doesn’t support)
    df = wbdata.get_dataframe(INDICATORS, country=country)

    # Reset index (because wbdata returns MultiIndex: date + country)
    df = df.reset_index()

    # Convert date column to datetime, then extract year
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year

    # Filter by years we want
    df = df[(df["year"] >= start_year) & (df["year"] <= end_year)]

    # Drop duplicate country column if present
    if "country" in df.columns:
        df = df.drop(columns=["country"])

    # Keep only year + indicators
    df = df.groupby("year")[["gdp_growth", "inflation", "unemployment"]].mean().reset_index()

    return df

if __name__ == "__main__":
    macro_df = fetch_macro()
    print(macro_df.head(10))
    macro_df.to_csv("macro_data.csv", index=False)
