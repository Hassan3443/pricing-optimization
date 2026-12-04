"""Build data/weekly_prices_quantities.csv from the real UCI "Online Retail" dataset.

Source: Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5BW33   (https://archive.ics.uci.edu/dataset/352/online+retail)
Real transactions of a UK online gift retailer, 01/12/2010 to 09/12/2011.

Download "Online Retail.xlsx" from that page and run from the repo root:
    python 01_prepare_data/prepare_data.py "Online Retail.xlsx"

Rules (fixed before looking at any fit):
  * UK customers only, cancellations (InvoiceNo starting with C) and non-positive quantity/price removed.
  * Three products of one family: the tissue boxes with the most selling weeks in the UK data
    (49, 46 and 45 weeks out of 53): 22094 Red Retrospot, 22098 Boudoir square, 22097 Swallow square.
  * Weekly list price = the most common UnitPrice among the lines of that week (ties go to the smaller price).
    In weeks without a sale there is no observed price: it is carried forward (then backward for the first weeks),
    so it is IMPUTED. The column sold_<name> is 1 for weeks with a sale and 0 for imputed weeks.
    Weekly quantity = total units sold that week (0 if none).
  * The first and last week are partial (the data starts and ends in the middle of a week).
  * Selecting products by number of selling weeks is a selection effect (active products), and the raw file is not
    in this repo, so the selection is only reproducible from the UCI download.
"""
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
    weeks = sorted(df["week"].unique())
    out = pd.DataFrame({"week_start": [str(w.start_time.date()) for w in weeks]})
    for code, name in CODES.items():
        x = df[df["StockCode"] == code]
        price = x.groupby("week")["UnitPrice"].agg(lambda v: v.mode().iat[0]).reindex(weeks).ffill().bfill()
        qty = x.groupby("week")["Quantity"].sum().reindex(weeks).fillna(0)
        out[f"price_{name}"] = price.values
        out[f"qty_{name}"] = qty.astype(int).values
        out[f"sold_{name}"] = (qty.values > 0).astype(int)
    target = os.path.join(DATA_DIR, "weekly_prices_quantities.csv")
    out.to_csv(target, index=False)
    print(out.shape, "rows written to data/weekly_prices_quantities.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Online Retail.xlsx")
