# Pricing Optimization with CVXPY

Project 1 ("Pricing Optimization") from the convex optimization project ideas.
We choose prices for 3 products to maximize revenue, check when that problem is convex, break convexity on purpose, then get a convex model back (as an approximation). The demand model is fitted from a real retail dataset.

## Data: what is real and what is assumed

**Real data.** UCI "Online Retail" dataset: real transactions of a UK online gift retailer, 01/12/2010 to 09/12/2011 (541,909 rows).
Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33 (page: https://archive.ics.uci.edu/dataset/352/online+retail). Reuse: cite it as above. The UCI page text I checked does not state a license; some third-party pages call it CC BY 4.0, which I did not confirm. The raw 23 MB file is not in this repo.

From it we built `data/weekly_prices_quantities.csv` (`prepare_data.py`): 53 weeks, 3 products of one family (tissue boxes: Retrospot 22094, Boudoir 22098, Swallow 22097; the three with the most selling weeks, 49, 46 and 45 of 53). UK customers only, cancellations removed. Weekly list price = most common unit price in that week, weekly quantity = units sold. The list price takes only 3 to 4 values (0.39, 1.25, 2.46, 2.51 GBP).

**Fitted from the data** (`fit_demand.py`, ordinary least squares of weekly quantity on weekly price, one line per product):

| product | a (units/week at price 0) | own-price slope B_ii | R^2 |
|---|---|---|---|
| Retrospot | 70.93 | 31.78 | 0.171 |
| Boudoir | 77.76 | 43.46 | 0.132 |
| Swallow | 59.62 | 31.98 | 0.116 |

The R^2 is low. Weekly quantity also depends on season (a spike in autumn 2011) and on wholesale buyers, so the slopes are descriptive, not causal price elasticities.

**Assumed** (the data does not contain it, or cannot identify it). All are in `data/products.csv` and explained in `fit_demand.py`:
- Unit cost 0.325 for all, chosen so that the minimum price (cost x 1.2) equals the lowest observed list price, 0.39.
- Maximum price 2.0 for all. Observed prices go up to 2.51, but only in a few weeks, and above about 2.0 the fitted demand gets close to zero.
- Capacity 80, 78, 54 units per week: the 90th percentile of the observed weekly quantity, rounded. The data has no stock levels.
- Cross-price effects: 5% of the product's own slope, small positive (weak complements). The three prices move together (correlation 0.6 to 0.7), so the data cannot separate them.
- Case 2 quadratic term c = 6.356, 7.605, 4.797 (0.40, 0.35 and 0.30 times B_ii / max price). It is added on purpose to break convexity, as the project asks.

Revenue is in GBP per week (price times weekly units).

## Run

```bash
pip install -r requirements.txt     # versions pinned to the ones used for the results below
python main.py
```

It prints everything below and writes the plots to `images/`. The console output of one run is in `run_output.txt`. To rebuild the data: download `Online Retail.xlsx` from the UCI page, then `python prepare_data.py "Online Retail.xlsx"` and `python fit_demand.py`.

## Setup

Products: Retrospot, Boudoir, Swallow tissue boxes. Prices `p` (3 numbers). Demand of product i:

    d(p) = a - B p                     (case 1)

`B` has the fitted own-price slopes on the diagonal (31.78, 43.46, 31.98) and small positive assumed off-diagonal entries (1.6 to 2.2).

Objective: maximize total revenue `R(p) = p . d(p)`.

Constraints:
- price between `cost * 1.2` = 0.39 (minimum 20% margin) and the maximum price 2.0
- demand at most the capacity (80, 78, 54 units)
- demand not negative

## Case 1: original model (convex problem)

`R(p) = a.p - p^T B p`. Gradient `a - (B + B^T) p`, Hessian `H = -(B + B^T)` (B is not symmetric, so the transpose is needed). It is constant. Its eigenvalues are -88.25, -65.62, -60.57, all negative, so `R` is strictly concave. Maximizing a concave function over a convex set is a convex problem (equivalently, `-R` is convex). The revenue function is concave, not convex; the optimization problem is the convex one.

How CVXPY sees it (DCP): `p^T B p = p^T B_sym p`, and `quad_form(p, B_sym)` with a PSD matrix is convex, so its negative is concave. Adding the affine term `a.p` keeps it concave, and the constraints are affine. CVXPY checks that `B_sym` is PSD itself (no `psd_wrap`). `problem.is_dcp()` is `True`. A DCP-compliant problem is provably convex (DCP is a sufficient rule set), so this alone is a valid proof here. The naive form `sum(p * (a - B p))` is **not** DCP even though the math is the same: a DCP failure says nothing about convexity, it only reflects how the expression is written. The Hessian gives the necessary and sufficient test for a twice-differentiable function.

Result (fitted data): prices 1.03, 0.81, 0.83 GBP, revenue 92.87 per week, demand 35.7, 38.3, 30.0. No constraint is active (an interior optimum).

## Case 2: non-convex modification

Demand gets a quadratic term, `d(p) = a - B p + c * p^2` (elementwise, c = 6.356, 7.605, 4.797). The decline of demand with the own price flattens at high prices. Demand is still non-increasing in the own price inside the price box (own-price slopes at the maximum price are -6.36, -13.04, -12.79). The term is a modelling choice made to break convexity, not an estimate from the data.

Revenue gets a cubic term: `R2(p) = a.p - p^T B p + sum c_i p_i^3`, Hessian `H2(p) = -(B + B^T) + diag(6 c p)`. It depends on `p`.

Why `R2` is not concave:
- `p_max = (2, 2, 2)` is feasible (demand 26.4, 12.6, 8.5). Eigenvalues of `H2` there: -8.43, 4.79, 14.30. Mixed signs, so `H2` is indefinite there, and by continuity at nearby points. Points just below `p_max` are interior and feasible (capacity is slack), so `H2` is not negative semidefinite on a set with non-empty interior, and `R2` is not concave on the feasible set.
- Explicit counterexample (three feasible points): `x = (2.00, 1.625, 1.306)`, `y = (1.363, 1.944, 1.351)`. The chord value `(R2(x)+R2(y))/2` is 110.03 but `R2` at the midpoint is 109.87, which is 0.15 lower. For a concave function it could not be lower. The gap is small next to the revenue, so the plot barely shows it (right plot in `images/case2_vs_case3_and_counterexample.png`). The Hessian argument above is the main proof.

What CVXPY says: the problem is not DCP. This is consistent with the Hessian result but it is not a proof (DCP is a sufficient rule set). The constraint `demand >= 0` also fails DCP, but only as a technicality: the demand slope in every price is <= 0 on the price box, so demand is smallest at `p_max` where it is 26.4, 12.6, 8.5 > 0. Hence `d >= 0` is redundant on the box and the feasible set is the box intersected with `{d2 <= capacity}`, which is convex (`d2` is convex). The non-convexity of case 2 is entirely in the objective.

To still get an answer we use a local solver (SciPy SLSQP) from 200 random feasible starts. All 200 converged to the same point (largest price difference between runs below 0.001): prices 2.00, 1.06, 0.99, revenue 122.33. A brute-force grid (61^3 prices) agrees: 122.33 at 2.00, 1.06, 0.98. This is evidence for the global maximum in this setup, not a proof. We found only one local optimum. Active constraint: max price of Retrospot.

## Case 3: convex approximation of case 2

We replace the quadratic term by its tangent line at the reference price `p0` (middle of the price range, 1.195): `c p^2 ~ c (2 p0 p - p0^2)`. Demand is linear again, `d3(p) = a3 - B3 p`, with `a3 = a - c p0^2` and `B3 = B - diag(2 c p0)`. The Hessian of `R3` is `-(B3 + B3^T)`, eigenvalues -52.96, -40.08, -31.73, so `R3` is concave and the problem is DCP. This depends on `p0`: for a `p0` near `p_max`, `B3` would stop being positive definite. The script asserts it.

**This is an approximation, not the same problem made convex.** Exactly, `R2(p) - R3(p) = sum c_i p_i (p_i - p0_i)^2 >= 0`. Also `d3 <= d2` everywhere, so the case 3 capacity constraint is looser than the true one; a case 3 optimum could break the true capacity (here it does not).

How good is it (fitted data):
- Case 3 optimum: prices 1.64, 1.12, 1.06, revenue 115.99 in the case 3 model.
- The same prices in the true case 2 model: revenue 118.15 (`R2 - R3` there is 2.16, matches the formula). Capacity holds.
- Loss versus the case 2 optimum (122.33): 4.18, which is 3.4%.
- At the case 2 optimum the case 3 model gives 113.75 instead of the true 122.33.

## Convex hull of the real data

`pricing/data_hull.py` builds the convex hull of the real data points and checks where the model solutions fall:
- Per product, the hull of the (price, weekly quantity) points in 2D (Retrospot 40 distinct points, 5 hull vertices, area 461.3; Boudoir 36 points, 5 vertices, area 433.8; Swallow 31 points, 5 vertices, area 423.5).
- The hull of the weekly price vectors (3 prices at once) in 3D: 11 distinct combinations, 8 hull vertices, volume 3.838.
- All three case solutions are inside the 3D price hull, and every (price, demand) pair is inside its 2D hull. So the solutions interpolate between observed situations and do not extrapolate. The check is weak in one respect: the data has only 3 to 4 price levels, so most of the hull is empty.

Plot: `images/data_convex_hull.png`.

![hull](images/data_convex_hull.png)

## Plots

`images/price_vs_revenue_3cases.png`: revenue against the Swallow price, same slice in all three panels (Retrospot and Boudoir fixed at the case 3 optimum), shared y-axis. Grey areas are infeasible (capacity or demand >= 0). The black dot is the best feasible point on the slice.

![3 cases](images/price_vs_revenue_3cases.png)

`images/case2_vs_case3_and_counterexample.png`: left, `R2` and `R3` on the same slice with the gap `sum c p (p - p0)^2` shaded; right, `R2` along the segment between the counterexample points, slightly below the straight line.

![case 2 vs 3](images/case2_vs_case3_and_counterexample.png)

## Limits

- Real data, but only 3 products and 53 weeks, and the fits are weak (R^2 0.12 to 0.17). The slopes are descriptive, not causal elasticities.
- Cost, capacity, maximum price, cross-price effects and the case 2 term are assumptions (listed above). The results depend on them.
- Cost only sets the minimum price. For cases 1 and 3 (linear demand) a profit objective `(p - cost) . d` has the same Hessian, because `cost . d` is affine in `p`. In case 2 it changes the diagonal by `-2 c_i cost_i`.
- In case 2 we found only one local optimum, so the non-convexity does not produce competing solutions here.

## Project structure and team split

The code is split into 6 parts, one per teammate. Each part is one file with one clear job. Names in the last column are slots to fill in.

| # | File | What it does | Owner |
|---|------|--------------|-------|
| 1 | `pricing/data_model.py`, `data/products.csv`, `prepare_data.py`, `fit_demand.py` | Real data (UCI Online Retail) and the fitted/assumed parameters, demand and revenue functions for the 3 cases, Hessians, feasibility check | _name_ |
| 2 | `pricing/case1_convex.py` | Case 1: the convex model in CVXPY (DCP check, solve) | _name_ |
| 3 | `pricing/case2_nonconvex.py` | Case 2: CVXPY refusal, SLSQP multistart, grid check | _name_ |
| 4 | `pricing/case3_restored.py` | Case 3: tangent-line approximation, solve, validation against case 2 | _name_ |
| 5 | `pricing/checks.py`, `pricing/data_hull.py` | Hessian eigenvalues, the concavity counterexample, convex hull of the real data | _name_ |
| 6 | `main.py` and `pricing/plots.py` | Runner that prints the results and summary, plus the plots | _name_ |

```
main.py                      # run this
pricing/
  data_model.py              # 1
  case1_convex.py            # 2
  case2_nonconvex.py         # 3
  case3_restored.py          # 4
  checks.py                  # 5
  data_hull.py               # 5
  plots.py                   # 6
data/products.csv            # 1 (fitted and assumed parameters)
data/weekly_prices_quantities.csv  # 1 (real weekly data)
prepare_data.py, fit_demand.py     # 1
images/                      # plots
run_output.txt               # console output of one run
requirements.txt
```

Parts 2 to 5, `data_hull.py` and `plots.py` import only from `data_model.py`, so each person can work on one file without touching the others. If you change a number in `data/products.csv`, rerun `python main.py` and update the results in this README.

The console output has one solver line ("Polishing not needed ...") printed by CVXPY with the pinned versions.

## Files

- `main.py` entry point
- `data/products.csv` fitted and assumed parameters
- `data/weekly_prices_quantities.csv` real weekly data (UCI Online Retail)
- `prepare_data.py`, `fit_demand.py` build and fit the data
- `pricing/` the 6 code parts (see above)
- `requirements.txt` pinned versions
- `run_output.txt` console output of one run
- `images/` plots
