"""Case 3: convex approximation of case 2 (tangent line), and its validation."""
import cvxpy as cp
import numpy as np
from pricing.data_model import (B3, B3_sym, a3, c, capacity, demand_2, p0, p_max, p_min, revenue_2, revenue_3)


# ---------------------------------------------------------------- case 3: restored convex (approximation)
def solve_case3(extra_A=None, extra_b=None):
    """extra_A p + extra_b <= 0 (rows): optional extra linear constraints, e.g. a data trust region."""
    p = cp.Variable(3)
    demand = a3 - B3 @ p
    revenue = a3 @ p - cp.quad_form(p, B3_sym)
    cons = [p <= p_max, p >= p_min, demand <= capacity, demand >= 0]
    if extra_A is not None:
        cons.append(extra_A @ p + extra_b <= 0)
    prob = cp.Problem(cp.Maximize(revenue), cons)
    if extra_A is None:
        print("Case 3 is DCP:", prob.is_dcp())
    prob.solve()
    return p.value, prob.value, prob.status


def validate_case3(p2, r2, p3, r3):
    print("\n=== Case 3 is an approximation of case 2 ===")
    print("Case 3 problem has the d3 >= 0 constraint, which is tighter than d2 >= 0 (d3 <= d2), and a looser capacity")
    print("  constraint, so its feasible set differs from case 2 in both directions.")
    print("Identity: R2(p) - R3(p) = sum_i c_i p_i (p_i - p0_i)^2  (exact; >= 0 needs p_i >= 0, true on the box)")
    print("  R3 <= R2 pointwise does not order the optimal values (the feasible sets differ).")
    gap_formula = float(np.sum(c * p3 * (p3 - p0) ** 2))
    print(f"  check at p3: R2 - R3 = {revenue_2(p3) - revenue_3(p3):.2f}  formula = {gap_formula:.2f}")
    true_at_p3 = revenue_2(p3)
    print(f"  p3 evaluated in the TRUE case-2 model: revenue {true_at_p3:.2f}  (case 3 model said {r3:.2f})")
    print(f"  true demand at p3 = {demand_2(p3)}  capacity ok: {bool(np.all(demand_2(p3) <= capacity + 1e-6))}")
    print(f"  loss versus the case-2 optimum: {r2 - true_at_p3:.2f} ({100 * (r2 - true_at_p3) / r2:.1f}%)")
    print(f"  at the case-2 optimum the case-3 model gives {revenue_3(p2):.2f} vs true {r2:.2f} (error {r2 - revenue_3(p2):.2f})")
    print("  d3 <= d2 everywhere, so the case-3 capacity constraint is looser than the true one:")
    print("  a case-3 optimum could violate the true capacity. Here it does not.")
    return true_at_p3
