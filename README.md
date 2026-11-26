# Pricing Optimization with CVXPY

Project 1 ("Pricing Optimization") from the convex optimization project ideas.
We choose prices for 3 products to maximize revenue, check when that problem is convex, break convexity on purpose, then restore it.

**All data is synthetic.** The demand numbers, costs and capacities are made up for this exercise. The results say nothing about a real business.

## Run

```bash
pip install -r requirements.txt
python pricing_optimization.py
```

It prints the results and writes the plots to `images/`. The console output of one run is in `run_output.txt`.

## Setup

Products: Basic, Standard, Premium. Prices `p` (3 numbers). Demand of each product depends on all prices (small positive cross effects, so the products are substitutes):

    d(p) = a - B p          (case 1)

Objective: maximize total revenue `R(p) = p . d(p)`.

Constraints (same in every case):
- price between `cost * 1.2` (minimum 20% margin) and a maximum price per product
- demand at most the production capacity of each product
- demand not negative

## Case 1: original model (convex)

`R(p) = a.p - p^T B p`. The Hessian is `-(B + B^T)`, a constant matrix. All its eigenvalues are negative (-6.63, -4.58, -3.79), so `R` is strictly concave. Maximizing a concave function over a convex set (box and linear constraints) is a convex problem. Equivalent view: minimizing `-R`, which is convex.

Note on wording: the revenue function itself is concave, not convex. The optimization problem is convex because we maximize a concave function.

CVXPY confirms it: `problem.is_dcp()` is `True`, and it solves with the default solver.

Result (synthetic): prices 16.86, 15.27, 17.63, revenue 2447.77. Only the Premium capacity (40 units) is active; demand is 58.3, 49.8 and 40.0.

## Case 2: non-convex modification

We add a quadratic term to demand: `d(p) = a - B p + c * p^2` (elementwise). Meaning in the story: demand curls up at high prices, like a prestige effect. This is a modelling choice made to break convexity, not a claim about real customers.

Revenue now has a cubic term `c * p^3`. The Hessian is `-(B + B^T) + diag(6 c p)`. It depends on `p`. At the top of the price box, `p = (30, 35, 40)`, its largest eigenvalue is +2.28, so the Hessian is not negative definite there and `R` is not concave. Maximizing it is not a convex problem.

CVXPY confirms it: `is_dcp()` is `False` and CVXPY refuses to solve it.

To still get an answer we use a local solver (SciPy SLSQP) from 200 random starts. All feasible runs ended at the same point: prices 30.00, 14.26, 40.00, revenue 3419.40. We did not find a second local optimum in this setup. Because the problem is non-convex there is no guarantee that this is the global maximum.

## Case 3: restored convexity

We replace the quadratic term by its tangent line around a reference price `p0` (middle of the price range): `c p^2 ~ c (2 p0 p - p0^2)`. Demand is linear again, `d(p) = a3 - B3 p`. The Hessian of revenue is `-(B3 + B3^T)`, eigenvalues -4.06, -1.94, -1.08, so `R` is concave again. `is_dcp()` is `True`. (The script asserts that `B3` is positive definite.)

Result (synthetic): prices 23.00, 20.23, 34.76, revenue 3178.75.

## Plots

`images/price_vs_revenue_3cases.png` shows revenue as the Premium price varies, with the other prices fixed at the optimum of each case:

![3 cases](images/price_vs_revenue_3cases.png)

- Case 1: a clean concave hump.
- Case 2: the curve bends upward at high prices (the cubic term), so it is not concave, and the best point sits on the upper price bound.
- Case 3: a concave hump again.

Also: `images/overlay.png` (the three curves together) and `images/case2_surface.png` (revenue surface over two prices for case 2).

## Insights and limits

- Convexity is a property of the model, not of "pricing" in general. One extra term in the demand function was enough to lose it.
- When the problem is convex, CVXPY gives a global optimum and can check `is_dcp()` for us. In the non-convex case we only get local optima from a heuristic search.
- Revenue values of the three cases are not comparable with each other: each case uses a different demand model.
- Limits: synthetic data, only 3 products, linear demand in case 1, and no real price elasticity estimate.

## Files

- `pricing_optimization.py` all code
- `requirements.txt`
- `run_output.txt` console output of one run
- `images/` plots
