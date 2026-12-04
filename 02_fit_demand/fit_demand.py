"""Fit the demand parameters from the real weekly data and write data/products.csv.

Run from the repo root:  python 02_fit_demand/fit_demand.py | tee 02_fit_demand/fit_output.txt   (reads data/weekly_prices_quantities.csv, see prepare_data.py)

FROM THE DATA (real):
  a_i, B_ii : ordinary least squares of weekly quantity on weekly list price, one line per product,
              q = a - B_ii * price, on all 53 weeks. Weeks without a sale have an imputed price (see prepare_data.py);
              the fit without them is printed as a sensitivity check. R^2 is low (about 0.1 to 0.2) and the data is
              L-shaped, not linear (see the table of mean quantity per price level), so B_ii is a descriptive slope,
              not a causal elasticity, and the price is confounded with time (a price cut and the autumn demand peak).
  capacity  : 90th percentile of the observed weekly quantity (rounded). Assumed definition, the data has no stock levels.
ASSUMED (not identifiable or not in the data):
  max_price : 2.0 for all. A round number inside the observed range (0.39 to 2.51). No price between 1.25 and 2.46 was
              ever observed. The fitted own-price lines reach zero at a/B_ii = 2.23, 1.79 and 1.86, so for Boudoir and
              Swallow demand >= 0 binds before 2.0 in cases 1 and 3.
  unit_cost : 0.325 for all, chosen so that the minimum price (cost x 1.2, a 20% markup) equals the lowest observed
              list price, 0.39.
  B_ij (i != j): 5% of the row's own slope B_ii, small positive (weak complements). The three prices move together
              (correlation 0.6 to 0.7), so the data cannot separate cross-price effects.
  c_i (case 2): the quadratic term is added ON PURPOSE to break concavity, as the project asks.
              c_i = k_i * B_ii / max_price with k = 0.40, 0.35, 0.30. Demand stays non-increasing in the
              own price (k < 0.5), and the Hessian is not negative semidefinite at max price (checked by main.py).
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

NAMES = ["Retrospot", "Boudoir", "Swallow"]
CODES = {"Retrospot": "22094", "Boudoir": "22098", "Swallow": "22097"}
UNIT_COST, MIN_MARKUP, CROSS_SHARE, MAX_PRICE = 0.325, 0.20, 0.05, 2.0
K = {"Retrospot": 0.40, "Boudoir": 0.35, "Swallow": 0.30}


def main():
    d = pd.read_csv(os.path.join(DATA_DIR, "weekly_prices_quantities.csv"))
    rows, fit = [], {}
    print("Fit on all 53 weeks (price in imputed weeks is carried forward):")
    for n in NAMES:
        p, q = d[f"price_{n}"].to_numpy(float), d[f"qty_{n}"].to_numpy(float)
        slope, a = np.polyfit(p, q, 1)
        r2 = np.corrcoef(p, q)[0, 1] ** 2
        fit[n] = dict(a=round(a, 2), b=round(-slope, 2), cap=float(np.round(np.percentile(q, 90))))
        print(f"  {n}: a={a:.2f} B_ii={-slope:.2f} R2={r2:.3f} zero crossing a/B_ii={a / -slope:.2f}")
    print("Sensitivity: fit only on weeks with a sale (observed prices only):")
    for n in NAMES:
        m = d[f"sold_{n}"] == 1
        p, q = d.loc[m, f"price_{n}"].to_numpy(float), d.loc[m, f"qty_{n}"].to_numpy(float)
        slope, a = np.polyfit(p, q, 1)
        print(f"  {n}: weeks={m.sum()} a={a:.2f} B_ii={-slope:.2f} R2={np.corrcoef(p, q)[0, 1] ** 2:.3f}")
    pc = d[[f"price_{n}" for n in NAMES]].corr().to_numpy()
    print("Correlation between the weekly prices:",
          ", ".join(f"{NAMES[i]}-{NAMES[j]} {pc[i, j]:.2f}" for i in range(3) for j in range(i + 1, 3)))
    print("Observed mean weekly quantity and revenue per list price level (all weeks, imputed included):")
    for n in NAMES:
        g = d.groupby(f"price_{n}")[f"qty_{n}"].agg(["count", "mean"])
        print(f"  {n}: " + "; ".join(f"price {p:.2f}: {int(r['count'])} weeks, mean qty {r['mean']:.1f}, "
                                      f"mean revenue {p * r['mean']:.1f}" for p, r in g.iterrows()))
    for n in NAMES:
        f = fit[n]
        row = dict(product=n, stock_code=CODES[n], base_demand_a=f["a"], unit_cost=UNIT_COST, min_markup=MIN_MARKUP,
                   max_price=MAX_PRICE, capacity=f["cap"], quad_term_c=round(K[n] * f["b"] / MAX_PRICE, 3))
        for m in NAMES:
            row[f"B_to_{m}"] = f["b"] if m == n else round(CROSS_SHARE * f["b"], 3)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "products.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
