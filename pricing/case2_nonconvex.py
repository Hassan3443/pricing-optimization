"""Case 2: the non-convex model. CVXPY refuses it, so we use SLSQP multistart plus a grid check."""
from scipy.optimize import minimize
import cvxpy as cp
import numpy as np
import warnings
from pricing.data_model import (B, a, c, capacity, demand_2, feasible, p_max, p_min, revenue_2)


# ---------------------------------------------------------------- case 2: non-convex
def try_case2_in_cvxpy():
    p = cp.Variable(3)
    demand = a - B @ p + cp.multiply(c, cp.square(p))
    revenue = cp.sum(cp.multiply(p, demand))
    cons = {"p <= p_max": p <= p_max, "p >= p_min": p >= p_min,
            "demand <= capacity": demand <= capacity, "demand >= 0": demand >= 0}
    prob = cp.Problem(cp.Maximize(revenue), list(cons.values()))
    print("Case 2 objective and constraints in CVXPY:")
    print("  problem is DCP:", prob.is_dcp(), "(failing DCP is consistent with non-convexity, it is not a proof)")
    for name, con in cons.items():
        print(f"  constraint '{name}' is DCP: {con.is_dcp()}")
    print("  'demand >= 0' fails DCP only as a technicality. Own-price slope of d2 at p_max is",
          -np.diag(B) + 2 * c * p_max, "and cross slopes are <= 0,")
    print("  so d2 is non-increasing in every price on the box and smallest at p_max:", demand_2(p_max))
    print("  -> d >= 0 is redundant on the box, the feasible set is box AND {d2 <= capacity} (convex).")
    print("  The non-convexity of case 2 is entirely in the objective.")
    offdiag_ok = bool(np.all(B - np.diag(np.diag(B)) >= 0))
    slopes_ok = offdiag_ok and bool(np.all(-np.diag(B) + 2 * c * p_max <= 1e-12) and np.all(demand_2(p_max) > 0))
    assert slopes_ok, "demand >= 0 redundancy check failed"
    try:
        prob.solve()
    except cp.error.DCPError as e:
        print("  CVXPY refuses to solve it:", " ".join(str(e).split())[:110], "...")


def solve_case2_multistart(n_starts=200, seed=0, pmax=None):
    """Local solver (SLSQP) from many random feasible starts. No guarantee of the global maximum."""
    rng = np.random.default_rng(seed)
    cons = [{"type": "ineq", "fun": lambda p: capacity - demand_2(p)},
            {"type": "ineq", "fun": lambda p: demand_2(p)}]
    hi = p_max if pmax is None else np.full(3, pmax)
    bounds = list(zip(p_min, hi))
    found, n_fail = [], 0
    for _ in range(n_starts):
        x0 = rng.uniform(p_min, hi)
        for _ in range(500):  # draw until the start is feasible
            if feasible(x0, demand_2):
                break
            x0 = rng.uniform(p_min, hi)
        else:
            n_fail += 1  # no feasible start found: counted as rejected
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # SLSQP clips to bounds, harmless
            r = minimize(lambda p: -revenue_2(p), x0, bounds=bounds, constraints=cons, method="SLSQP")
        if r.success and feasible(r.x, demand_2, tol=1e-5):
            found.append((-r.fun, r.x))
        else:
            n_fail += 1
    found.sort(key=lambda t: -t[0])
    return found, n_fail


def grid_check_case2(n=61):
    """Brute-force grid over the price box, as an independent check of the multistart result."""
    g = [np.linspace(lo, hi, n) for lo, hi in zip(p_min, p_max)]
    P = np.stack(np.meshgrid(*g, indexing="ij"), axis=-1).reshape(-1, 3)
    D = a - P @ B.T + c * P**2
    ok = np.all(D <= capacity, axis=1) & np.all(D >= 0, axis=1)
    R = np.sum(P * D, axis=1)
    R[~ok] = -np.inf
    k = int(np.argmax(R))
    return R[k], P[k]
