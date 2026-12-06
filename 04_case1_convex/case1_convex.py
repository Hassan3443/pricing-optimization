"""Case 1: the original model, solved with CVXPY (convex problem)."""
import cvxpy as cp
from model import a, B, B_sym, p_min, p_max, capacity


# ---------------------------------------------------------------- case 1: convex model in CVXPY
def solve_case1():
    p = cp.Variable(3)
    demand = a - B @ p
    # R(p) = a.p - p^T B p = a.p - p^T B_sym p. quad_form(p, PSD matrix) is convex, so its
    # negative is concave; adding the affine a.p keeps it concave. CVXPY checks that B_sym is PSD.
    revenue = a @ p - cp.quad_form(p, B_sym)
    constraints = [p <= p_max, p >= p_min, demand <= capacity, demand >= 0]
    prob = cp.Problem(cp.Maximize(revenue), constraints)
    print("Case 1 is DCP:", prob.is_dcp())
    
    naive_revenue = cp.sum(cp.multiply(p, demand))
    naive_prob = cp.Problem(cp.Maximize(naive_revenue), constraints)
    print("  (the naive form sum(p * demand) is DCP:", naive_prob.is_dcp(),
          "-> same math, different form. DCP-compliant => convex; DCP failure => no conclusion)")
    prob.solve()
    return p.value, prob.value, prob.status
