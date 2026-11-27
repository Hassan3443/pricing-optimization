"""Case 1: the original model, solved with CVXPY (convex problem)."""
import cvxpy as cp
from pricing.data_model import (B, B_sym, a, capacity, p_max, p_min)


# ---------------------------------------------------------------- case 1: convex model in CVXPY
def solve_case1():
    p = cp.Variable(3)
    demand = a - B @ p
    # R(p) = a.p - p^T B p = a.p - p^T B_sym p. quad_form(p, PSD matrix) is convex, so its
    # negative is concave; adding the affine a.p keeps it concave. CVXPY checks that B_sym is PSD.
    revenue = a @ p - cp.quad_form(p, B_sym)
    cons = [p <= p_max, p >= p_min, demand <= capacity, demand >= 0]
    prob = cp.Problem(cp.Maximize(revenue), cons)
    print("Case 1 is DCP:", prob.is_dcp())
    naive = cp.Problem(cp.Maximize(cp.sum(cp.multiply(p, demand))), cons)
    print("  (the naive form sum(p * demand) is DCP:", naive.is_dcp(),
          "-> same math, different form. DCP-compliant => convex; DCP failure => no conclusion)")
    prob.solve()
    return p.value, prob.value, prob.status
