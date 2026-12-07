"""Download "Online Retail.xlsx" from:
https://archive.ics.uci.edu/dataset/352/online+retail

Prepare weekly prices and quantities using the UCI Online Retail dataset.
Run: python 01_prepare_data/prepare_data.py "Online Retail.xlsx"

- We use UK transactions only, remove cancelled invoices, cancel rows where (quantity or price is not positive).
- We focus on 3 tissue box products:
22094 (Retrospot), 22098 (Boudoir), 22097 (Swallow)."""

import os
import sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
CODES = {"22094": "Retrospot", "22098": "Boudoir", "22097": "Swallow"}


def main(path):
    df = pd.read_excel(path)
    df["StockCode"] = df["StockCode"].astype(str)
    df = df[(~df["InvoiceNo"].astype(str).str.startswith("C")) & (df["Quantity"] > 0)
            & (df["UnitPrice"] > 0) & (df["Country"] == "United Kingdom")]
    df["week"] = df["InvoiceDate"].dt.to_period("W")
    weeks = sorted(df["week"].unique()) #from oldest to newest
    out = pd.DataFrame({"week_start": [str(w.start_time.date()) for w in weeks]})
    for code, name in CODES.items():
        x = df[df["StockCode"] == code]
        weekly_price = x.groupby("week")["UnitPrice"].agg(lambda v: v.mode().iloc[0]).reindex(weeks).ffill().bfill() #mode sorted ascendingly, we take the first one = the lowest price
        weekly_qty = x.groupby("week")["Quantity"].sum().reindex(weeks).fillna(0)
        out[f"price_{name}"] = weekly_price.values
        out[f"qty_{name}"] = weekly_qty.astype(int).values
        out[f"sold_{name}"] = (weekly_qty.values > 0).astype(int)
        
    output_path = os.path.join(DATA_DIR, "weekly_prices_quantities.csv")
    out.to_csv(output_path, index=False)
    print(out.shape, "rows written to data/weekly_prices_quantities.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Online Retail.xlsx")
