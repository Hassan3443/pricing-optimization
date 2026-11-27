"""Main runner (member 6): runs the three cases, the checks and the plots, prints the summary.

Run from the repo root:  python main.py

Pricing Optimization with CVXPY. Three cases:
  1. Original: linear demand. Revenue is concave, so maximizing it is a convex problem.
  2. Non-convex: a quadratic term is added to demand. Revenue gets a cubic term and an
     indefinite Hessian.
  3. Restored convex: the quadratic term is replaced by its tangent line at a reference
     price p0. This is an APPROXIMATION of case 2, not the same problem.

DATA: real weekly prices and quantities of 3 products from the UCI "Online Retail" dataset (see README).
Demand slopes are fitted from it. Cost, capacity, max price, cross effects and the case 2 term are assumptions
(see fit_demand.py).
"""
import numpy as np
from pricing.data_model import active_constraints, demand_1, demand_2, demand_3
from pricing.case1_convex import solve_case1
from pricing.case2_nonconvex import try_case2_in_cvxpy, solve_case2_multistart, grid_check_case2
from pricing.case3_restored import solve_case3, validate_case3
from pricing.checks import check_convexity

from pricing.plots import make_plots
from pricing.data_hull import hull_analysis, plot_hulls


def main():
    print("Real data (UCI Online Retail, UK): 3 tissue boxes. Demand slopes fitted, other parameters assumed.\n")
    p1, r1, s1 = solve_case1()
    print(f"  status={s1}  prices={p1}  revenue={r1:.2f}  demand={demand_1(p1)}")
    print("  active constraints:", active_constraints(p1, demand_1), "\n")

    try_case2_in_cvxpy()
    found, n_fail = solve_case2_multistart()
    r2, p2 = found[0]
    spread = max(np.max(np.abs(x - p2)) for _, x in found)
    print(f"  SLSQP multistart: {len(found)} feasible converged runs, {n_fail} rejected")
    print(f"  best revenue={r2:.2f} at prices={p2}; largest price difference between runs = {spread:.3f}")
    print(f"  demand at best point={demand_2(p2)}  (d >= 0 is slack: {bool(np.all(demand_2(p2) > 1e-3))})")
    print("  active constraints:", active_constraints(p2, demand_2))
    rg, pg = grid_check_case2()
    print(f"  grid check (61^3 points): best revenue={rg:.2f} at prices={pg}\n")

    p3, r3, s3 = solve_case3()
    print(f"  status={s3}  prices={p3}  revenue(model 3)={r3:.2f}  demand={demand_3(p3)}")
    print("  active constraints:", active_constraints(p3, demand_3))

    cx, cy = check_convexity(p2)
    true3 = validate_case3(p2, r2, p3, r3)
    make_plots(p1, p2, p3, cx, cy)
    # case 3 is judged in the TRUE model (demand_2), as validate_case3 does
    sols = {"case 1": (p1, demand_1(p1)), "case 2": (p2, demand_2(p2)), "case 3": (p3, demand_2(p3))}
    hA, hb = hull_analysis(sols)
    p3h, r3h, s3h = solve_case3(hA, hb)
    print(f"  Case 3 re-solved inside the 3D price hull (convex trust region): status={s3h} prices={p3h.round(3)} model revenue={r3h:.2f}")
    print(f"  Same prices as without the hull: {bool(np.allclose(p3h, p3, atol=1e-3))}. The hull constraint is " + ("INACTIVE." if np.allclose(p3h, p3, atol=1e-3) else "ACTIVE."))
    plot_hulls(sols)
    print("\nSaved plots to images/.")

    print("\nSummary (revenue in GBP per week, demand model fitted from real data)")
    print(f"{'case':44s}{'prices':26s}{'revenue':>9s}")
    print(f"{'1 original (own model)':44s}{str(p1.round(2)):26s}{r1:9.2f}")
    print(f"{'2 non-convex, local best (true model)':44s}{str(p2.round(2)):26s}{r2:9.2f}")
    print(f"{'3 restored, model value':44s}{str(p3.round(2)):26s}{r3:9.2f}")
    print(f"{'3 restored, prices evaluated in true model 2':44s}{str(p3.round(2)):26s}{true3:9.2f}")
    print("Revenue in case 1 and case 2 comes from different demand models, so those two numbers are not comparable.")
    print("Case 1 prices are model output from a linear fit (R2 0.12 to 0.17), not a pricing recommendation. See README Limits.")


if __name__ == "__main__":
    main()
