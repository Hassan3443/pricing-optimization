# Pricing Optimization with CVXPY

Project 1 ("Pricing Optimization") from the convex optimization project ideas.
We choose prices for 3 products to maximize revenue, check when that problem is convex, break convexity on purpose, then get a convex model back (as an approximation). The demand model is fitted from a real retail dataset.

## Data: what is real and what is assumed

**Real data.** UCI "Online Retail" dataset: real transactions of a UK online gift retailer, 01/12/2010 to 09/12/2011 (541,909 rows).
Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33 (page: https://archive.ics.uci.edu/dataset/352/online+retail). License: CC BY 4.0 (stated on the UCI page, checked 27 Nov 2026), so cite it as above. The raw 23 MB file is not in this repo.

From it we built `data/weekly_prices_quantities.csv` (`01_prepare_data/prepare_data.py`): 53 weeks, 3 products of one family (tissue boxes: Retrospot 22094, Boudoir 22098, Swallow 22097; the three with the most selling weeks, 49, 46 and 45 of 53). UK customers only, cancellations removed. Weekly list price = most common unit price in that week (ties go to the smaller price), weekly quantity = units sold. The list price takes only 4 values (0.39, 1.25, 2.46, 2.51 GBP), and no price between 1.25 and 2.46 was ever observed.

Data caveats (all in `01_prepare_data/prepare_data.py` and `02_fit_demand/fit_demand.py`):
- **Imputed prices.** In weeks with no sale there is no observed price. It is carried forward (backward for the first weeks). The columns `sold_*` mark weeks with a sale; 19 of the 159 product-weeks have an imputed price. The fit without them is printed in `fit_output.txt` and is close (B_ii 31.88, 46.22, 32.97 instead of 31.78, 43.46, 31.98). The hulls below use weeks with a sale only.
- **Partial weeks.** The first and last week are partial (the data starts and ends mid-week).
- **Selection effect.** The three products were chosen because they sell in the most weeks. They are active products, not a random sample, and the raw file is not in the repo, so the choice is reproducible only from the UCI download.

**Fitted from the data** (`02_fit_demand/fit_demand.py`, ordinary least squares of weekly quantity on weekly price, one line per product):

| product | a (units/week at price 0) | own-price slope B_ii | R^2 |
|---|---|---|---|
| Retrospot | 70.93 | 31.78 | 0.171 |
| Boudoir | 77.76 | 43.46 | 0.132 |
| Swallow | 59.62 | 31.98 | 0.116 |

The R^2 is low (full output in `fit_output.txt`). Weekly quantity also depends on season (a spike in autumn 2011) and on wholesale buyers, so the slopes are descriptive, not causal price elasticities. The three weekly prices are correlated (0.62 to 0.73).

**The linear model is misspecified.** The data is L-shaped, not a line: most weeks sit at 0.39 with large quantities and the rest at 1.25 or above with tiny ones. The mean weekly revenue per observed price level falls with price (Retrospot: 26.4 at 0.39, 14.0 at 1.25, 7.0 at 2.46, see `fit_output.txt`). Price is also tied to time (a price change coincides with the autumn 2011 spike). So the interior optimum of case 1 (prices around 0.8 to 1.0, a range with almost no observations between 0.39 and 1.25) is an artifact of the linear model. **The case 1 prices are model output, not a pricing recommendation.**

**Assumed** (the data does not contain it, or cannot identify it). All are in `data/products.csv` and explained in `02_fit_demand/fit_demand.py`:
- Unit cost 0.325 for all, chosen so that the minimum price (cost x 1.2) equals the lowest observed list price, 0.39.
- Maximum price 2.0 for all: a round bound inside the observed range (0.39 to 2.51), nothing more. The fitted own-price lines reach zero demand at a/B_ii = 2.23, 1.79 and 1.86, so for Boudoir and Swallow the constraint demand >= 0 binds before 2.0 in cases 1 and 3. In case 2 it stays redundant. The case 2 optimum keeps the Retrospot price at whatever bound is set (`sensitivity_pmax_output.txt`: revenue 116.73, 119.96, 122.33, 125.23 for a maximum of 1.5, 1.8, 2.0, 2.2), so that result comes from the assumption, not from the data.
- Capacity 80, 78, 54 units per week: the 90th percentile of the observed weekly quantity, rounded. The data has no stock levels.
- Cross-price effects: 5% of the product's own slope, small positive (weak complements). The three prices move together (correlation 0.6 to 0.7), so the data cannot separate them.
- Case 2 quadratic term c = 6.356, 7.605, 4.797 (0.40, 0.35 and 0.30 times B_ii / max price). It is added on purpose to break convexity, as the project asks.

Revenue is in GBP per week (price times weekly units).

## Run

```bash
pip install -r requirements.txt     # versions pinned to the ones used for the results below
python main.py
```

`main.py` runs the stages in the order below and prints everything here. Other scripts, all run from the repo root: `python 06_case2_nonconvex/sensitivity_pmax.py` (maximum price sensitivity), `python tests/test_model.py` (plain asserts). The console output of one run is in `run_output.txt`. To rebuild the data: download `Online Retail.xlsx` from the UCI page, then `python 01_prepare_data/prepare_data.py "Online Retail.xlsx"` and `python 02_fit_demand/fit_demand.py | tee 02_fit_demand/fit_output.txt`.

## Setup

Products: Retrospot, Boudoir, Swallow tissue boxes. Prices `p` (3 numbers). Demand of product i:

    d(p) = a - B p                     (case 1)

`B` has the fitted own-price slopes on the diagonal (31.78, 43.46, 31.98) and small positive assumed off-diagonal entries (1.6 to 2.2).

Objective: maximize total revenue `R(p) = p . d(p)`.

Constraints:
- price between `cost * 1.2` = 0.39 (minimum 20% markup over cost) and the maximum price 2.0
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
- Explicit counterexample (three feasible points): `x = (2.00, 1.625, 1.306)`, `y = (1.363, 1.944, 1.351)`. The chord value `(R2(x)+R2(y))/2` is 110.03 but `R2` at the midpoint is 109.87, which is 0.152 lower. For a concave function it could not be lower. The gap is small next to the revenue, so the plot barely shows it (middle plot in `images/case2_vs_case3_and_counterexample.png`). The Hessian argument above is the main proof. The right plot shows where it comes from: the own second derivative `-2 B_ii + 6 c_i p_i` crosses zero for Retrospot above 1.67 and for Boudoir above 1.90 (Swallow stays negative on the box). Only non-concavity is claimed. Quasi-concavity is not ruled out.

What CVXPY says: the problem is not DCP. This is consistent with the Hessian result but it is not a proof (DCP is a sufficient rule set). The constraint `demand >= 0` also fails DCP, but only as a technicality: the demand slope in every price is <= 0 on the price box, so demand is smallest at `p_max` where it is 26.4, 12.6, 8.5 > 0. Hence `d >= 0` is redundant on the box and the feasible set is the box intersected with `{d2 <= capacity}`, which is convex (`d2` is convex). The non-convexity of case 2 is entirely in the objective.

To still get an answer we use a local solver (SciPy SLSQP) from 200 random feasible starts. All 200 converged to the same point (largest price difference between runs below 0.001): prices 2.00, 1.06, 0.99, revenue 122.33. A brute-force grid (61^3 prices) agrees: 122.33 at 2.00, 1.06, 0.98. This is evidence for the global maximum in this setup, not a proof. We found only one local optimum. Active constraint: max price of Retrospot.

## Case 3: convex approximation of case 2

We replace the quadratic term by its tangent line at the reference price `p0` (middle of the price range, 1.195): `c p^2 ~ c (2 p0 p - p0^2)`. Demand is linear again, `d3(p) = a3 - B3 p`, with `a3 = a - c p0^2` and `B3 = B - diag(2 c p0)`. The Hessian of `R3` is `-(B3 + B3^T)`, eigenvalues -52.96, -40.08, -31.73, so `R3` is concave and the problem is DCP. This holds as long as `2 c_i p0_i < B_ii` for every product (here 2 c p0 = 15.2, 18.2, 11.5 against B_ii = 31.8, 43.5, 32.0, so the ratio is 0.48, 0.42, 0.36). A `p0` near `p_max` is not the problem by itself; a large `c` or `p0` is. The script asserts positive definiteness.

**This is an approximation, not the same problem made convex.** Exactly, `R2(p) - R3(p) = sum c_i p_i (p_i - p0_i)^2 >= 0`. Also `d3 <= d2` everywhere, so the case 3 capacity constraint is looser than the true one (a case 3 optimum could break the true capacity; here it does not), while `d3 >= 0` is tighter than `d2 >= 0`. The two feasible sets therefore differ in both directions.

How good is it (fitted data):
- Case 3 optimum: prices 1.64, 1.12, 1.06, revenue 115.99 in the case 3 model.
- The same prices in the true case 2 model: revenue 118.15 (`R2 - R3` there is 2.16, matches the formula). Capacity holds.
- Loss versus the case 2 optimum (122.33): 4.18, which is 3.4%.
- At the case 2 optimum the case 3 model gives 113.75 instead of the true 122.33.

## Convex hull of the real data

`08_data_hull/data_hull.py` builds the convex hull of the real data points (weeks with a sale only) and checks where the model solutions fall:
- Per product, the hull of the (price, weekly quantity) points in 2D (Retrospot 38 distinct points, 4 hull vertices; Boudoir 34 points, 5 vertices; Swallow 29 points, 3 vertices).
- The hull of the weekly price vectors (3 prices at once) in 3D: weeks where all 3 products sold (38 weeks), 7 distinct combinations, 5 hull vertices.
- All three case solutions are inside the 3D price hull and every (price, demand) pair is inside its 2D hull (case 3 is tested with the true demand of model 2).

**This test is weak.** The 2D hulls are triangles reaching weekly quantities of about 400 and include points with quantities near zero, so nearly any solution is inside. It only shows that the prices are inside the observed price range. It does not validate the demand model, and it does not show that the solutions are well supported by data. As a stricter use, the 3D price hull is added to case 3 as linear constraints (a convex trust region). The solution does not change (prices 1.636, 1.123, 1.056), so the constraint is inactive.

Plot: `images/data_convex_hull.png`.

![hull](images/data_convex_hull.png)

## Plots

`images/price_vs_revenue_3cases.png`: revenue against the Retrospot price, same slice in all three panels (Boudoir and Swallow fixed at the case 3 optimum). Retrospot is used because it is the product whose own second derivative of `R2` changes sign inside the box (Swallow's does not, so a Swallow slice looks concave), shared y-axis. Grey areas are infeasible (capacity or demand >= 0). The black dot is the best feasible point on the slice.

![3 cases](images/price_vs_revenue_3cases.png)

`images/case2_vs_case3_and_counterexample.png`: left, `R2` and `R3` on the same slice with the gap `sum c p (p - p0)^2` shaded; middle, `R2` along the segment between the counterexample points, slightly below the straight line; right, the own second derivative of `R2` for each product.

![case 2 vs 3](images/case2_vs_case3_and_counterexample.png)

## Limits

- Real data, but only 3 products and 53 weeks, and the fits are weak (R^2 0.12 to 0.17). The slopes are descriptive, not causal elasticities.
- Cost, capacity, maximum price, cross-price effects and the case 2 term are assumptions (listed above). The results depend on them.
- Cost only sets the minimum price. For cases 1 and 3 (linear demand) a profit objective `(p - cost) . d` has the same Hessian, because `cost . d` is affine in `p`. In case 2 it changes the diagonal by `-2 c_i cost_i`.
- In case 2 we found only one local optimum, so the non-convexity does not produce competing solutions here.
- The revenue of case 1 (92.87) and case 2 (122.33) comes from different demand models, so the two numbers are not comparable. Case 2 raises revenue because the added term raises demand at high prices.
- The linear fit is misspecified (L-shaped data, price confounded with time), see the Data section.
- In this README, "not concave" and "concave" refer to the revenue function; "convex problem" refers to maximizing a concave function over a convex set.

## Project layout and run order

The code is split by pipeline stage. Each stage is one numbered folder, and `main.py` runs them in this order.

| Stage | Folder | What it does |
|---|------|--------------|
| 1 | `01_prepare_data/` | Builds `data/weekly_prices_quantities.csv` from the raw UCI `Online Retail.xlsx`: UK customers, cancellations removed, weekly list price and weekly quantity for the 3 tissue boxes |
| 2 | `02_fit_demand/` | Fits the demand slopes from that weekly data and writes `data/products.csv`; the assumed parameters (cost, capacity, max price, cross effects, the case 2 term) are set here too |
| 3 | `03_model/` | Loads the parameters and defines demand, revenue, Hessians and the feasibility check for the three cases. Shared by every later stage |
| 4 | `04_case1_convex/` | Case 1: the convex model in CVXPY (DCP check, solve) |
| 5 | `05_convexity_checks/` | Hessian eigenvalues for the three cases, and an explicit counterexample showing case 2's revenue is not concave |
| 6 | `06_case2_nonconvex/` | Case 2: CVXPY refusal, SLSQP multistart, grid check. Also holds the maximum price sensitivity script |
| 7 | `07_case3_restored/` | Case 3: tangent-line approximation, solve, and the validation against case 2 |
| 8 | `08_data_hull/` | Convex hull of the real weekly points, and case 3 re-solved inside the 3D price hull |
| 9 | `09_plots/` | The three figures in `images/` |

```
main.py                                       # runs stages 4 to 9 in order, prints the summary
01_prepare_data/prepare_data.py               # 1  needs the raw UCI .xlsx
02_fit_demand/fit_demand.py                   # 2  writes data/products.csv
02_fit_demand/fit_output.txt                  #    fit output and the per price level table
03_model/model.py                             # 3  parameters, demand, revenue, Hessians, feasibility
04_case1_convex/case1_convex.py               # 4
05_convexity_checks/checks.py                 # 5
06_case2_nonconvex/case2_nonconvex.py         # 6
06_case2_nonconvex/sensitivity_pmax.py        # 6  maximum price sensitivity
06_case2_nonconvex/sensitivity_pmax_output.txt
07_case3_restored/case3_restored.py            # 7
08_data_hull/data_hull.py                     # 8
09_plots/plots.py                             # 9
data/products.csv                             # fitted and assumed parameters
data/weekly_prices_quantities.csv             # real weekly data
tests/test_model.py                           # plain asserts
images/                                       # plots
run_output.txt                                # console output of one run
requirements.txt
```

Every stage after 03 imports from `03_model/model.py` and from nothing else, so a stage can be changed without touching the others. `main.py` puts each stage folder on `sys.path`, which is how the stages import each other by plain module name, so run it from the repo root. If you change a number in `data/products.csv`, rerun `python main.py` and update the results in this README.

The console output has a few solver lines ("Polishing not needed ...") printed by CVXPY with the pinned versions. A full run takes about 20 seconds. Checked with Python 3.10 and the pinned versions.

## Files

- `main.py` entry point, runs the stages in order
- `01_prepare_data/` builds `data/weekly_prices_quantities.csv` from the raw UCI file
- `02_fit_demand/` fits the slopes and writes `data/products.csv`
- `03_model/` the shared model: parameters, demand, revenue, Hessians, feasibility
- `04_case1_convex/` to `09_plots/` the stages of the pipeline (see above)
- `data/products.csv` fitted and assumed parameters
- `data/weekly_prices_quantities.csv` real weekly data (UCI Online Retail)
- `requirements.txt` pinned versions
- `run_output.txt` console output of one run
- `02_fit_demand/fit_output.txt` fit, sensitivity and per price level table
- `06_case2_nonconvex/sensitivity_pmax.py`, `06_case2_nonconvex/sensitivity_pmax_output.txt` maximum price sensitivity
- `tests/test_model.py` plain asserts
- `images/` plots
