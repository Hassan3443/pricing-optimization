"""Fit the demand parameters from the real weekly data and write data/products.csv.

Run:  python fit_demand.py       (reads data/weekly_prices_quantities.csv, see prepare_data.py)

FROM THE DATA (real):
  a_i, B_ii : ordinary least squares of weekly quantity on weekly list price, one line per product,
              q = a - B_ii * price. The R^2 of each fit is printed. It is low (about 0.1 to 0.2): weekly quantity
              also depends on season and on wholesale buyers, so B_ii is a descriptive slope, not a causal elasticity.
  capacity  : 90th percentile of the observed weekly quantity (rounded). Assumed definition, the data has no stock levels.
ASSUMED (not identifiable or not in the data):
  max_price : 2.0 for all. Observed list prices go up to 2.51 but only in a few weeks; above about 2.0 the fitted
              linear demand with the cross terms gets close to zero, so the model is kept inside the well-observed range.
  unit_cost : 0.325 for all, chosen so that the minimum price (cost x 1.2) equals the lowest observed list price, 0.39.
  B_ij (i != j): 5% of the row's own slope B_ii, small positive (weak complements). The three prices move together
              (correlation 0.6 to 0.7), so the data cannot separate cross-price effects.
  c_i (case 2): the quadratic term is added ON PURPOSE to break convexity, as the project asks.
              c_i = k_i * B_ii / max_price with k = 0.40, 0.35, 0.30. Demand stays non-increasing in the
              own price (k < 0.5), and the Hessian is not negative semidefinite at max price (checked by main.py).
"""
import numpy as np
import pandas as pd

NAMES = ["Retrospot", "Boudoir", "Swallow"]
CODES = {"Retrospot": "22094", "Boudoir": "22098", "Swallow": "22097"}
UNIT_COST, MIN_MARGIN, CROSS_SHARE, MAX_PRICE = 0.325, 0.20, 0.05, 2.0
K = {"Retrospot": 0.40, "Boudoir": 0.35, "Swallow": 0.30}


def main():
    d = pd.read_csv("data/weekly_prices_quantities.csv")
    rows, fit = [], {}
    for n in NAMES:
        p, q = d[f"price_{n}"].to_numpy(float), d[f"qty_{n}"].to_numpy(float)
        slope, a = np.polyfit(p, q, 1)
        r2 = np.corrcoef(p, q)[0, 1] ** 2
        fit[n] = dict(a=round(a, 2), b=round(-slope, 2), r2=r2, pmax=float(p.max()),
                      cap=float(np.round(np.percentile(q, 90))), weeks=len(p))
        print(f"{n}: a={a:.2f} B_ii={-slope:.2f} R2={r2:.3f} weeks={len(p)}")
    for n in NAMES:
        f = fit[n]
        row = dict(product=n, stock_code=CODES[n], base_demand_a=f["a"], unit_cost=UNIT_COST, min_margin=MIN_MARGIN,
                   max_price=MAX_PRICE, capacity=f["cap"], quad_term_c=round(K[n] * f["b"] / MAX_PRICE, 3))
        for m in NAMES:
            row[f"B_to_{m}"] = f["b"] if m == n else round(CROSS_SHARE * f["b"], 3)
        rows.append(row)
    pd.DataFrame(rows).to_csv("data/products.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
