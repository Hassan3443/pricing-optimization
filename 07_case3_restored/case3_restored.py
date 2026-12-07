import cvxpy as cp
import numpy as np

from model import (
    B3,
    B3_sym,
    a3,
    c,
    capacity,
    demand_2,
    p0,
    p_max,
    p_min,
    revenue_2,
    revenue_3,
)
def solve_case3(extra_A=None, extra_b=None):
    prices = cp.Variable(3)
    demand = a3 - B3 @ prices
    revenue = a3 @ prices - cp.quad_form(prices, B3_sym)
    constraints = [
        prices <= p_max,
        prices >= p_min,
        demand <= capacity,
        demand >= 0,
    ]
    if extra_A is not None:
        constraints.append(extra_A @ prices + extra_b <= 0)
    problem = cp.Problem(
        cp.Maximize(revenue),
        constraints
    )
    if extra_A is None:
        print("Case 3 is DCP:", problem.is_dcp())
    problem.solve()
    return prices.value, problem.value, problem.status
def validate_case3(p2, r2, p3, r3):
    true_revenue = revenue_2(p3)
    approximate_revenue = revenue_3(p3)
    expected_gap = float(np.sum(c * p3 * (p3 - p0) ** 2))
    print(
        f"  Check at p3: R2 - R3 = "
        f"{true_revenue - approximate_revenue:.2f}, "
        f"formula = {expected_gap:.2f}"
    )
    print(
        f"  p3 evaluated in true Case 2 model: "
        f"revenue = {true_revenue:.2f} "
        f"(Case 3 predicted {r3:.2f})"
    )
    true_demand = demand_2(p3)
    capacity_ok = bool(np.all(true_demand <= capacity + 1e-6))
    print(
        f"  True demand at p3 = {true_demand}, "
        f"capacity ok: {capacity_ok}"
    )
    revenue_loss = r2 - true_revenue
    loss_percentage = 100 * revenue_loss / r2
    print(
        f"  Loss vs Case 2 optimum: "
        f"{revenue_loss:.2f} ({loss_percentage:.1f}%)"
    )
    approximate_at_p2 = revenue_3(p2)
    print(
        f"  At Case 2 optimum, Case 3 gives "
        f"{approximate_at_p2:.2f} vs true {r2:.2f} "
        f"(error {r2 - approximate_at_p2:.2f})"
    )
    return true_revenue
