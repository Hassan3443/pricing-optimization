"""Case 3: convex approximation of case 2 (tangent line), and its validation."""
import cvxpy as cp
import numpy as np
from model import (B3, B3_sym, a3, c, capacity, demand_2, p0, p_max, p_min, revenue_2, revenue_3)


# ---------------------------------------------------------------- case 3: restored convex (approximation)
def solve_case3(extra_A=None, extra_b=None):
    """extra_A p + extra_b <= 0 (rows): optional extra linear constraints, e.g. a data trust region."""
    p = cp.Variable(3)
    demand = a3 - B3 @ p
    revenue = a3 @ p - cp.quad_form(p, B3_sym)
    constraints = [p <= p_max, 
            p >= p_min, 
            demand <= capacity, 
            demand >= 0]
    if extra_A is not None:
        constraints.append(extra_A @ p + extra_b <= 0)
    prob = cp.Problem(cp.Maximize(revenue), constraints)
    if extra_A is None:
        print("Case 3 is DCP:", prob.is_dcp())
    prob.solve()
    
    return p.value, prob.value, prob.status


def validate_case3(p2, r2, p3, r3):
    """Compare Case 3 optimal prices against the true Case 2 model."""
    print("\n=== Case 3 is an approximation of Case 2 ===")
    true_at_p3 = revenue_2(p3)
    approx_at_p3 = revenue_3(p3)
    gap_formula = float(np.sum(c * p3 * (p3 - p0) ** 2))
    print(f"  Check at p3: R2 - R3 = {true_at_p3 - approx_at_p3:.2f}, formula = {gap_formula:.2f}")
    print(f"  p3 evaluated in true Case 2 model: revenue = {true_at_p3:.2f} (Case 3 predicted {r3:.2f})")
    true_demand = demand_2(p3)
    cap_ok = bool(np.all(true_demand <= capacity + 1e-6))
    print(f"  True demand at p3 = {true_demand}, capacity ok: {cap_ok}")
    loss = r2 - true_at_p3
    loss_pct = 100 * loss / r2
    print(f"  Loss vs Case 2 optimum: {loss:.2f} ({loss_pct:.1f}%)")
    approx_at_p2 = revenue_3(p2)
    print(f"  At Case 2 optimum, Case 3 gives {approx_at_p2:.2f} vs true {r2:.2f} (error {r2 - approx_at_p2:.2f})")

    return true_at_p3