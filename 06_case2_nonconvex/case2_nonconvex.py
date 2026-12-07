from scipy.optimize import minimize
import cvxpy as cp
import numpy as np
import warnings
from model import (B, a, c, capacity, demand_2, feasible, p_max, p_min, revenue_2)


def try_case2_in_cvxpy():
    p = cp.Variable(3)
    demand = a - B @ p + cp.multiply(c, cp.square(p))
    revenue = cp.sum(cp.multiply(p, demand))

    cons = {
        "p <= p_max": p <= p_max,
        "p >= p_min": p >= p_min,
        "demand <= capacity": demand <= capacity,
        "demand >= 0": demand >= 0,
    }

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

    offdiag_ok = True
    for i in range(len(a)):
        for j in range(len(a)):
            if i != j and B[i, j] < 0:
                offdiag_ok = False

    own_slopes_at_max = -np.diag(B) + 2 * c * p_max
    slopes_ok = offdiag_ok and np.all(own_slopes_at_max <= 1e-12) and np.all(demand_2(p_max) > 0)
    assert slopes_ok, "demand >= 0 redundancy check failed"

    print("  Own-price slope at p_max:", own_slopes_at_max)
    print("  Demand at p_max:", demand_2(p_max), "(all > 0, so feasible set is still convex)")

    try:
        prob.solve()
    except cp.error.DCPError as e:
        short_msg = " ".join(str(e).split())[:110]
        print("  CVXPY refuses to solve it:", short_msg, "...")


def neg_revenue_2(p):
    return -revenue_2(p)


def cap_constraint(p):
    return capacity - demand_2(p)


def nonneg_constraint(p):
    return demand_2(p)


def get_revenue(item):
    return item[0]


def solve_case2_multistart(n_starts=200, seed=0, pmax=None):
    rng = np.random.default_rng(seed)

    cons = [
        {"type": "ineq", "fun": cap_constraint},
        {"type": "ineq", "fun": nonneg_constraint},
    ]

    hi = p_max if pmax is None else np.full(3, pmax)
    bounds = list(zip(p_min, hi))

    found = []
    n_fail = 0

    for _ in range(n_starts):
        x0 = rng.uniform(p_min, hi)

        for _ in range(500):
            if feasible(x0, demand_2):
                break
            x0 = rng.uniform(p_min, hi)
        else:
            n_fail += 1
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r = minimize(neg_revenue_2, x0, bounds=bounds, constraints=cons, method="SLSQP")

        if r.success and feasible(r.x, demand_2, tol=1e-5):
            found.append((-r.fun, r.x))
        else:
            n_fail += 1

    found.sort(key=get_revenue, reverse=True)
    return found, n_fail


def grid_check_case2(n=61):
    p1 = np.linspace(p_min[0], p_max[0], n)
    p2 = np.linspace(p_min[1], p_max[1], n)
    p3 = np.linspace(p_min[2], p_max[2], n)

    grid = np.meshgrid(p1, p2, p3, indexing="ij")
    P = np.stack(grid, axis=-1).reshape(-1, 3)

    D = a - P @ B.T + c * (P ** 2)
    valid_cap = np.all(D <= capacity, axis=1)
    valid_nonneg = np.all(D >= 0, axis=1)
    ok = valid_cap & valid_nonneg

    R = np.sum(P * D, axis=1)
    R[~ok] = -np.inf

    best_idx = int(np.argmax(R))
    return R[best_idx], P[best_idx]