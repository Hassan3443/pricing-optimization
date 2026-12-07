"""Fit the demand parameters from the real weekly data and write data/products.csv.
Run from the repo root:  python 02_fit_demand/fit_demand.py | tee 02_fit_demand/fit_output.txt   (reads data/weekly_prices_quantities.csv, see prepare_data.py)

Real data: a_i and B_ii estimated using OLS q = a - B_ii * price on 53 weeks per product 
capacity: the rounded 90th percentile of weekly sales.
Assumptions: max_price = 2.0, unit_cost = 0.325 (0.325 * 1.2 = 0.39), and cross-price effects B_ij = 5% of B_ii."""

import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

PRODUCTS = ["Retrospot", "Boudoir", "Swallow"]
CODES = {"Retrospot": "22094", "Boudoir": "22098", "Swallow": "22097"}

UNIT_COST = 0.325
MIN_MARKUP = 0.20    
CROSS_SHARE = 0.05     
MAX_PRICE = 2.0
K = {"Retrospot": 0.40, "Boudoir": 0.35, "Swallow": 0.30}


def main():
    d = pd.read_csv(os.path.join(DATA_DIR, "weekly_prices_quantities.csv"))
    rows, fit = [], {}
    
    print("Fit on all 53 weeks (price in imputed weeks is carried forward):")
    for n in PRODUCTS:
        p, q = d[f"price_{n}"].to_numpy(float), d[f"qty_{n}"].to_numpy(float)
        slope, a = np.polyfit(p, q, 1)
        r2 = np.corrcoef(p, q)[0, 1] ** 2
        cap = float(np.round(np.percentile(q, 90)))

        fit[n] = {"a": round(a, 2), "b": round(-slope, 2), "cap": cap}
        print(f"  {n}: a={a:.2f} B_ii={-slope:.2f} R2={r2:.3f} zero crossing a/B_ii={a / -slope:.2f}")
        
    print("Sensitivity: fit only on weeks with a sale (observed prices only):")
    for n in PRODUCTS:
        sold_mask = d[f"sold_{n}"] == 1
        p, q = d.loc[sold_mask, f"price_{n}"].to_numpy(float), d.loc[sold_mask, f"qty_{n}"].to_numpy(float)
        slope, a = np.polyfit(p, q, 1)
        r2 = np.corrcoef(p, q)[0, 1] ** 2
        print(f"  {n}: weeks={sold_mask.sum()} a={a:.2f} B_ii={-slope:.2f} R2={r2:.3f}")

    corr_matrix = d[[f"price_{n}" for n in PRODUCTS]].corr().to_numpy()
    corr_parts = []
    for i in range(3):
        for j in range(i + 1, 3): # El +1 to avoid duplicates and self-correlation
            corr_parts.append(f"{PRODUCTS[i]}-{PRODUCTS[j]} {corr_matrix[i, j]:.2f}")
    print("Correlation between the weekly prices:", ", ".join(corr_parts))

    print("Observed mean weekly quantity and revenue per list price level (all weeks, imputed included):")
    for n in PRODUCTS:
        grouped = d.groupby(f"price_{n}")[f"qty_{n}"].agg(["count", "mean"])
        level_parts = []
        for price_val, row_stats in grouped.iterrows():
            count = int(row_stats["count"])
            mean_qty = row_stats["mean"]
            mean_rev = price_val * mean_qty
            level_parts.append(f"price {price_val:.2f}: {count} weeks, mean qty {mean_qty:.1f}, mean revenue {mean_rev:.1f}")
        print(f"  {n}: " + "; ".join(level_parts))

    # Save final parameters to data/products.csv
    for n in PRODUCTS:
        f = fit[n]
        row = {
            "product": n,
            "stock_code": CODES[n],
            "base_demand_a": f["a"],
            "unit_cost": UNIT_COST,
            "min_markup": MIN_MARKUP,
            "max_price": MAX_PRICE,
            "capacity": f["cap"],
            "quad_term_c": round(K[n] * f["b"] / MAX_PRICE, 3),
        }
        for m in PRODUCTS:
            if m == n:
                row[f"B_to_{m}"] = f["b"]
            else:
                row[f"B_to_{m}"] = round(CROSS_SHARE * f["b"], 3)
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(os.path.join(DATA_DIR, "products.csv"), index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()