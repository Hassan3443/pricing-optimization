import os
import sys
import numpy as np

root = os.path.dirname(os.path.abspath(__file__))
folders = [ "03_model","04_case1_convex","05_convexity_checks","06_case2_nonconvex",
    "07_case3_restored","08_data_hull","09_plots",]
for folder in folders:
    sys.path.append(os.path.join(root, folder))

from model import active_constraints, demand_1, demand_2, demand_3
from case1_convex import solve_case1
from checks import check_convexity
from case2_nonconvex import try_case2_in_cvxpy, solve_case2_multistart, grid_check_case2
from case3_restored import solve_case3, validate_case3
from data_hull import hull_analysis, plot_hulls
from plots import make_plots


def main():
    
    p1, r1, s1 = solve_case1()
    print("Case 1:", s1)
    print("  prices:", np.round(p1, 2), "demand:", np.round(demand_1(p1), 1), f"revenue: {r1:.2f}")
    print("  active:", active_constraints(p1, demand_1))

    cx, cy = check_convexity()

    print()
    try_case2_in_cvxpy()
    found, n_fail = solve_case2_multistart()
    r2, p2 = found[0]

    diffs = [np.max(np.abs(p - p2)) for _, p in found]
    print(f"SLSQP runs: {len(found)} ok, {n_fail} failed (max diff = {max(diffs):.3f})")
    print("  prices:", np.round(p2, 2), "demand:", np.round(demand_2(p2), 1), f"revenue: {r2:.2f}")
    print("  active:", active_constraints(p2, demand_2))

    rg, pg = grid_check_case2()
    print("  grid check:", np.round(pg, 2), f"revenue: {rg:.2f}\n")

    p3, r3, s3 = solve_case3()
    print("Case 3:", s3)
    print("  prices:", np.round(p3, 2), "demand:", np.round(demand_3(p3), 1), f"revenue: {r3:.2f}")
    print("  active:", active_constraints(p3, demand_3))
    true3 = validate_case3(p2, r2, p3, r3)

    sols = {
        "case 1": (p1, demand_1(p1)),
        "case 2": (p2, demand_2(p2)),
        "case 3": (p3, demand_2(p3)),
    }
    hA, hb = hull_analysis(sols)
    p3_hull, r3_hull, s3_hull = solve_case3(hA, hb)
    print("Case 3 with hull:", s3_hull, "prices:", np.round(p3_hull, 3), f"revenue: {r3_hull:.2f}")
    if np.allclose(p3_hull, p3, atol=1e-3):
        print("  same solution as without hull (constraint inactive)")
    else:
        print("  hull constraint changed the solution")

    make_plots(p3, cx, cy)
    plot_hulls(sols)
    print("\nDone, plots saved in images")

    print("\nSummary:")
    print(f"  Case 1 (convex):           prices={np.round(p1, 2)}  rev={r1:.2f}")
    print(f"  Case 2 (non-convex):       prices={np.round(p2, 2)}  rev={r2:.2f}")
    print(f"  Case 3 (restored model):   prices={np.round(p3, 2)}  rev={r3:.2f}")
    print(f"  Case 3 (in true model 2):  prices={np.round(p3, 2)}  rev={true3:.2f}")

if __name__ == "__main__":
    main()