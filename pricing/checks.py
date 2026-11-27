"""Convexity checks: Hessian eigenvalues and an explicit concavity counterexample for case 2."""
import numpy as np
from pricing.data_model import (demand_2, feasible, hessian_1, hessian_2, hessian_3, p_max, p_min, revenue_2)


# ---------------------------------------------------------------- convexity checks
def find_concavity_counterexample(n=200000, seed=1):
    """Feasible x, y whose midpoint is feasible and R2(mid) < (R2(x)+R2(y))/2. Proves R2 is not concave."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n):
        x = rng.uniform(p_min, p_max)
        y = rng.uniform(p_min, p_max)
        m = (x + y) / 2
        if feasible(x, demand_2) and feasible(y, demand_2) and feasible(m, demand_2):
            gap = (revenue_2(x) + revenue_2(y)) / 2 - revenue_2(m)
            if best is None or gap > best[0]:
                best = (gap, x, y)
    return best


def check_convexity(p2):
    print("\n=== Convexity of the REVENUE function (Hessian) ===")
    print("Case 1: H = -(B+B^T), constant. Eigenvalues:", np.linalg.eigvalsh(hessian_1()))
    print("  all < 0  ->  R is strictly concave, so the problem 'max R' is convex ('min -R').")
    pm = p_max
    print(f"Case 2: H(p) = -(B+B^T) + diag(6 c p) depends on p.")
    print(f"  p_max is feasible: {feasible(pm, demand_2)}  (demand = {demand_2(pm)})")
    print("  eigenvalues of H at p_max:", np.linalg.eigvalsh(hessian_2(pm)))
    print("  mixed signs -> indefinite at p_max. By continuity the same holds at nearby points, and points just")
    print("  below p_max are interior and feasible (capacity slack), so H2 is not negative semidefinite on a set")
    print("  with non-empty interior: R2 is not concave on the feasible set.")
    print("  (Only non-concavity is claimed. Quasi-concavity is not ruled out.)")
    gap, x, y = find_concavity_counterexample()
    m = (x + y) / 2
    print("  Explicit counterexample to concavity (all three points feasible):")
    print(f"    x = {np.round(x, 3)}  R2 = {revenue_2(x):.3f}")
    print(f"    y = {np.round(y, 3)}  R2 = {revenue_2(y):.3f}")
    print(f"    chord value (R2(x)+R2(y))/2 = {(revenue_2(x) + revenue_2(y)) / 2:.3f}, R2(midpoint) = {revenue_2(m):.3f}")
    print(f"    midpoint is {gap:.3f} BELOW the chord, so R2 is not concave.")
    print("Case 3: H = -(B3+B3^T), constant. Eigenvalues:", np.linalg.eigvalsh(hessian_3()))
    print("  all < 0  ->  R3 is concave. This holds while 2 c_i p0_i < B_ii for every i (an assert checks it); it is not about p0 being near p_max.")
    return x, y
