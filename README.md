# Pricing Optimization with CVXPY

Project 1 ("Pricing Optimization") from the convex optimization project ideas.
We choose prices for 3 products to maximize revenue, check when that problem is convex, break convexity on purpose, then get a convex model back (as an approximation).

**All data is synthetic.** It is stored in `data/products.csv` (one row per product: base demand, cost, margin, max price, capacity, the case 2 term and the price-effect matrix B), and `pricing/data_model.py` loads it. Edit that file to try other numbers.  The demand numbers, costs and capacities are made up for this exercise. The results say nothing about a real business.

## Run

```bash
pip install -r requirements.txt     # versions pinned to the ones used for the results below
python main.py
```

It prints everything below and writes the plots to `images/`. The console output of one run is in `run_output.txt`.

## Setup

Products: Basic, Standard, Premium. Prices `p` (3 numbers). Demand of product i:

    d(p) = a - B p                     (case 1)

`B` has the own-price effect on the diagonal (3.0, 2.5, 2.0) and small positive off-diagonal entries (0.1 to 0.5): a higher price of one product lowers demand for the others a little (weak complements, like items bought together).

Objective: maximize total revenue `R(p) = p . d(p)`.

Constraints:
- price between `cost * 1.2` (minimum 20% margin) and a maximum price (30, 35, 40)
- demand at most the capacity (60, 50, 40 units)
- demand not negative

## Case 1: original model (convex problem)

`R(p) = a.p - p^T B p`. Gradient `a - (B + B^T) p`, Hessian `H = -(B + B^T)` (B is not symmetric, so the transpose is needed). It is constant. Its eigenvalues are -6.63, -4.58, -3.79, all negative, so `R` is strictly concave. Maximizing a concave function over a convex set is a convex problem (equivalently, `-R` is convex). The revenue function is concave, not convex; the optimization problem is the convex one.

How CVXPY sees it (DCP): `p^T B p = p^T B_sym p`, and `quad_form(p, B_sym)` with a PSD matrix is convex, so its negative is concave. Adding the affine term `a.p` keeps it concave, and the constraints are affine. CVXPY checks that `B_sym` is PSD itself (no `psd_wrap`). `problem.is_dcp()` is `True`. A DCP-compliant problem is provably convex (DCP is a sufficient rule set), so this alone is a valid proof here. The naive form `sum(p * (a - B p))` is **not** DCP even though the math is the same: a DCP failure says nothing about convexity, it only reflects how the expression is written. The Hessian gives the necessary and sufficient test for a twice-differentiable function.

Result (synthetic): prices 16.86, 15.27, 17.63, revenue 2447.77. Active constraint: Premium capacity (demand 40.0). Standard demand is 49.8 of 50, nearly binding.

## Case 2: non-convex modification

Demand gets a quadratic term, `d(p) = a - B p + c * p^2` (elementwise, c = 0.035, 0.03, 0.025). The decline of demand with the own price flattens at high prices. Demand is still non-increasing in the own price inside the price box; the term is a modelling choice made to break convexity, not a claim about real customers.

Revenue gets a cubic term: `R2(p) = a.p - p^T B p + sum c_i p_i^3`, Hessian `H2(p) = -(B + B^T) + diag(6 c p)`. It depends on `p`.

Why `R2` is not concave:
- `p_max = (30, 35, 40)` is feasible (demand 36, 25.25, 30). Eigenvalues of `H2` there: -0.34, 1.67, 2.28. Mixed signs, so `H2` is indefinite there, and by continuity at nearby points. Points just below `p_max` are interior and feasible (capacity is slack), so `H2` is not negative semidefinite on a set with non-empty interior, and `R2` is not concave on the feasible set.
- Explicit counterexample (three feasible points): `x = (27.35, 18.27, 39.93)`, `y = (21.80, 34.64, 24.69)`. The chord value `(R2(x)+R2(y))/2` is 3256.1 but `R2` at the midpoint is 3197.4, which is 58.7 lower. For a concave function it could not be lower. The right plot in `images/case2_vs_case3_and_counterexample.png` shows this.

What CVXPY says: the problem is not DCP. This is consistent with the Hessian result but it is not a proof (DCP is a sufficient rule set). The constraint `demand >= 0` also fails DCP, but only as a technicality: the demand slope in every price is <= 0 on the price box (own-price slopes at `p_max` are -0.9, -0.4, 0.0, cross slopes are negative or zero), so demand is smallest at `p_max` where it is 36, 25.25, 30 > 0. Hence `d >= 0` is redundant on the box and the feasible set is the box intersected with `{d2 <= capacity}`, which is convex (`d2` is convex). The non-convexity of case 2 is entirely in the objective.

To still get an answer we use a local solver (SciPy SLSQP) from 200 random feasible starts. All 200 converged to the same point (largest price difference between runs 0.001): prices 30.00, 14.26, 40.00, revenue 3419.40. A brute-force grid (61^3 prices) agrees: 3419.40 at 30.00, 14.26, 40.00. This is evidence for the global maximum in this setup, not a proof. We found only one local optimum. Active constraints: max price Basic and Premium.

## Case 3: convex approximation of case 2

We replace the quadratic term by its tangent line at the reference price `p0` (middle of the price range): `c p^2 ~ c (2 p0 p - p0^2)`. Demand is linear again, `d3(p) = a3 - B3 p` with `a3 = a - c p0^2`, `B3 = B - diag(2 c p0)`. The Hessian of `R3` is `-(B3 + B3^T)`, eigenvalues -4.06, -1.94, -1.08, so `R3` is concave and the problem is DCP. This depends on `p0`: for a `p0` near `p_max`, `B3` would stop being positive definite. The script asserts it.

**This is an approximation, not the same problem made convex.** Exactly, `R2(p) - R3(p) = sum c_i p_i (p_i - p0_i)^2 >= 0`. Also `d3 <= d2` everywhere, so the case 3 capacity constraint is looser than the true one; a case 3 optimum could break the true capacity (here it does not).

How good is it (synthetic data):
- Case 3 optimum: prices 23.00, 20.23, 34.76. The case 3 model says revenue 3178.75. In the true case 2 model the same prices give 3251.12 (the gap formula gives exactly 72.37).
- The case 2 optimum gives 3419.40. So using the convex approximation costs 168.28 (4.9%) in true revenue.
- At the case 2 optimum, the case 3 model is off by 342.69 (3076.71 vs 3419.40).

So the restoration changes the answer clearly. Other ways to keep convexity, not implemented: re-linearize around the current solution until it stops changing (successive convex approximation), restrict the price box to where the Hessian is negative semidefinite, or use a smaller `c`.

## Plots

`images/price_vs_revenue_3cases.png`: revenue against the Premium price, same slice in all three panels (Basic and Standard fixed at the case 3 optimum), shared y-axis. Grey areas are infeasible (capacity or demand >= 0). The dot is the best feasible point on that slice, not the full 3D optimum. Case 1 is a concave hump (on this slice the unconstrained peak, near 15.8, lies just inside the infeasible region, and the best feasible point is on the capacity boundary), case 2 rises faster at high prices (not concave), case 3 is a flatter concave hump.

![3 cases](images/price_vs_revenue_3cases.png)

`images/case2_vs_case3_and_counterexample.png`: left, `R2` and `R3` on the same slice with the gap `sum c p (p - p0)^2` shaded; right, `R2` along the segment between the counterexample points, below the straight line.

![case 2 vs 3](images/case2_vs_case3_and_counterexample.png)

## Limits

- Synthetic data, only 3 products, no real price elasticity estimate.
- Cost only sets the minimum price. For cases 1 and 3 (linear demand) a profit objective `(p - cost) . d` has the same Hessian, because `cost . d` is affine in `p`. In case 2 it changes the diagonal by `-2 c_i cost_i`.
- In case 2 we found only one local optimum, so the non-convexity does not produce competing solutions here.

## Project structure and team split

The code is split into 6 parts, one per teammate. Each part is one file with one clear job. Names in the last column are slots to fill in.

| # | File | What it does | Owner |
|---|------|--------------|-------|
| 1 | `pricing/data_model.py` and `data/products.csv` | Loads the synthetic data, demand and revenue functions for the 3 cases, Hessians, feasibility check | _name_ |
| 2 | `pricing/case1_convex.py` | Case 1: the convex model in CVXPY (DCP check, solve) | _name_ |
| 3 | `pricing/case2_nonconvex.py` | Case 2: CVXPY refusal, SLSQP multistart, grid check | _name_ |
| 4 | `pricing/case3_restored.py` | Case 3: tangent-line approximation, solve, validation against case 2 | _name_ |
| 5 | `pricing/checks.py` | Hessian eigenvalues and the concavity counterexample | _name_ |
| 6 | `main.py` and `pricing/plots.py` | Runner that prints the results and summary, plus the plots | _name_ |

```
main.py                      # run this
pricing/
  data_model.py              # 1
  case1_convex.py            # 2
  case2_nonconvex.py         # 3
  case3_restored.py          # 4
  checks.py                  # 5
  plots.py                   # 6
data/products.csv            # 1 (the synthetic data)
images/                      # plots
run_output.txt               # console output of one run
requirements.txt
```

Parts 2 to 5 and `plots.py` import only from `data_model.py`, so each person can work on one file without touching the others. If you change a number in `data_model.py`, rerun `python main.py` and update the results in this README.

The split changed no results: case 2 revenue 3419.40 (grid check 3419.40), case 3 prices in the true model 3251.12, as before. The console output now has one extra line from the solver ("Polishing not needed ...") that was already printed by the old single file with the pinned versions.

## Files

- `main.py` entry point
- `data/products.csv` the synthetic data
- `pricing/` the 6 code parts (see above)
- `requirements.txt` pinned versions
- `run_output.txt` console output of one run
- `images/` plots
