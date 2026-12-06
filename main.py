"""Main runner: runs the stages in order and prints the summary.

Run from the repo root:  python main.py

Stages, in the order they run (one folder each, numbered):
  01_prepare_data/      build data/weekly_prices_quantities.csv from the raw UCI file (not run here, needs the .xlsx)
  02_fit_demand/        fit the demand slopes, write data/products.csv (not run here, data/products.csv is committed)
  03_model/             parameters and the demand, revenue, Hessian and feasibility functions (imported, not run)
  04_case1_convex/      case 1: linear demand, revenue is concave, so maximizing it is a convex problem
  05_convexity_checks/  Hessian eigenvalues and an explicit counterexample showing case 2's revenue is not concave
  06_case2_nonconvex/   case 2: a quadratic term breaks convexity; CVXPY refuses, SLSQP multistart plus a grid check
  07_case3_restored/    case 3: the quadratic term replaced by its tangent line, an APPROXIMATION of case 2
  08_data_hull/         convex hull of the real weekly points, and case 3 re-solved inside the 3D price hull
  09_plots/             the three figures in images/

DATA: real weekly prices and quantities of 3 products from the UCI "Online Retail" dataset (see README).
Demand slopes are fitted from it. Cost, capacity, max price, cross effects and the case 2 term are assumptions
(see 02_fit_demand/fit_demand.py).
"""
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
STAGES = ["03_model", "04_case1_convex", "05_convexity_checks", "06_case2_nonconvex",
          "07_case3_restored", "08_data_hull", "09_plots"]
for stage in reversed(STAGES):            # one entry per stage folder, so each stage imports its neighbours by name
    sys.path.insert(0, os.path.join(ROOT, stage))

from model import active_constraints, demand_1, demand_2, demand_3  
from case1_convex import solve_case1  
from checks import check_convexity 
from case2_nonconvex import try_case2_in_cvxpy, solve_case2_multistart, grid_check_case2 
from case3_restored import solve_case3, validate_case3  
from data_hull import hull_analysis, plot_hulls
from plots import make_plots 


def main():
    print("Real data (UCI Online Retail, UK): 3 tissue boxes. Demand slopes fitted, other parameters assumed.\n")

    # 04_case1_convex
    p1, r1, s1 = solve_case1()
    print(f"  status={s1}  prices={p1}  revenue={r1:.2f}  demand={demand_1(p1)}")
    print("  active constraints:", active_constraints(p1, demand_1), "\n")

    # 05_convexity_checks
    cx, cy = check_convexity()

    # 06_case2_nonconvex
    try_case2_in_cvxpy()
    found, n_fail = solve_case2_multistart()
    r2, p2 = found[0]
    max_diff = 0.0
    for _, prices_run in found:
        diff = np.max(np.abs(prices_run - p2))
        if diff > max_diff:
            max_diff = diff
            
    print(f"  SLSQP multistart: {len(found)} feasible converged runs, {n_fail} rejected")
    print(f"  best revenue={r2:.2f} at prices={p2}; largest price difference between runs = {max_diff:.3f}")
    print(f"  demand at best point={demand_2(p2)}  (d >= 0 is slack: {bool(np.all(demand_2(p2) > 1e-3))})")
    print("  active constraints:", active_constraints(p2, demand_2))
    
    rg, pg = grid_check_case2()
    print(f"  grid check (61^3 points): best revenue={rg:.2f} at prices={pg}\n")

    # 07_case3_restored
    p3, r3, s3 = solve_case3()
    print(f"  status={s3}  prices={p3}  revenue(model 3)={r3:.2f}  demand={demand_3(p3)}")
    print("  active constraints:", active_constraints(p3, demand_3))
    true3 = validate_case3(p2, r2, p3, r3)

    # 08_data_hull
    # case 3 is judged in the TRUE model (demand_2), as validate_case3 does
    sols = {"case 1": (p1, demand_1(p1)), 
            "case 2": (p2, demand_2(p2)), 
            "case 3": (p3, demand_2(p3))}
    hA, hb = hull_analysis(sols)
    p3h, r3h, s3h = solve_case3(hA, hb)
    same_prices = bool(np.allclose(p3h, p3, atol=1e-3))
    if same_prices:
        hull_status = "INACTIVE."
    else:
        hull_status = "ACTIVE."
    print(f"  Case 3 re-solved inside the 3D price hull (convex trust region): status={s3h} prices={p3h.round(3)} model revenue={r3h:.2f}")
    print(f"  Same prices as without the hull: {same_prices}. The hull constraint is {hull_status}")
    
    # 09_plots
    make_plots(p1, p2, p3, cx, cy)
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
