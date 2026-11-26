"""Pricing Optimization with CVXPY (Project 1 of the Convex Optimization project ideas).

Three cases are solved and compared:
  1. Original: linear demand, revenue is concave, so maximizing it is a convex problem.
  2. Non-convex: a quadratic term is added to demand, revenue gets a cubic term.
  3. Restored convex: the quadratic term is replaced by its tangent line, so demand is linear again.

ALL DATA IS SYNTHETIC. The numbers are made up for the exercise and do not come from a real shop.
"""
import warnings

import numpy as np
import cvxpy as cp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

np.set_printoptions(precision=3, suppress=True)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------- synthetic data
# 3 products. Demand of product i:  d_i(p) = a_i - sum_j B_ij p_j  (+ extra term in cases 2 and 3)
names = ["Basic", "Standard", "Premium"]
a = np.array([120.0, 100.0, 80.0])          # base demand (units) at price 0
B = np.array([[3.0, 0.5, 0.2],              # own-price effect on the diagonal,
              [0.4, 2.5, 0.3],              # small positive off-diagonal = substitutes
              [0.1, 0.2, 2.0]])
cost = np.array([5.0, 8.0, 12.0])           # unit cost
min_margin = 0.20                           # price must be at least cost * 1.2
p_max = np.array([30.0, 35.0, 40.0])        # maximum price
capacity = np.array([60.0, 50.0, 40.0])     # max units we can produce per product
p_min = cost * (1 + min_margin)

# Case 2 / 3 extra demand term strength (per product)
c_bad = np.array([0.035, 0.03, 0.025])      # +c p^2 : demand curls UP at high prices (non-convex case)

B_sym = (B + B.T) / 2

# Case 3 simplifies the case-2 demand by linearizing the quadratic term around a reference price p0:
#   c p^2  ~  c (2 p0 p - p0^2)   (tangent line at p0)
# The demand becomes linear again, d(p) = a3 - B3 p, with a3 = a - c p0^2 and B3 = B - diag(2 c p0).
p0 = (p_min + p_max) / 2   # reference price: middle of the allowed price range
a3 = a - c_bad * p0**2
B3 = B - np.diag(2 * c_bad * p0)
B3_sym = (B3 + B3.T) / 2
assert np.all(np.linalg.eigvalsh(B3_sym) > 0), "B3 must be positive definite for concavity"


def revenue_1(p):
    return p @ (a - B @ p)


def revenue_2(p):
    return p @ (a - B @ p + c_bad * p**2)


def revenue_3(p):
    return p @ (a3 - B3 @ p)


def demand_1(p): return a - B @ p
def demand_2(p): return a - B @ p + c_bad * p**2
def demand_3(p): return a3 - B3 @ p


def hessian_1():
    """Hessian of revenue in case 1: -(B + B^T), constant."""
    return -(B + B.T)


def hessian_2(p):
    """Hessian of revenue in case 2: -(B + B^T) + diag(6 c p)."""
    return -(B + B.T) + np.diag(6 * c_bad * p)


def hessian_3():
    """Hessian of revenue in case 3: -(B3 + B3^T), constant."""
    return -(B3 + B3.T)


# ---------------------------------------------------------------- case 1: convex model in CVXPY
def solve_case1():
    p = cp.Variable(3, nonneg=True)
    demand = a - B @ p
    # revenue = a.p - p^T B p, and p^T B p = p^T B_sym p, so quad_form is exact
    revenue = a @ p - cp.quad_form(p, cp.psd_wrap(B_sym))
    cons = [p <= p_max, p >= p_min, demand <= capacity, demand >= 0]
    prob = cp.Problem(cp.Maximize(revenue), cons)
    print("Case 1 is DCP:", prob.is_dcp())
    prob.solve()
    return p.value, prob.value, prob.status


# ---------------------------------------------------------------- case 2: non-convex, CVXPY must refuse
def try_case2_in_cvxpy():
    p = cp.Variable(3, nonneg=True)
    demand = a - B @ p + cp.multiply(c_bad, cp.square(p))
    revenue = cp.sum(cp.multiply(p, demand))        # product of two variable expressions
    prob = cp.Problem(cp.Maximize(revenue), [p <= p_max, p >= p_min])
    print("Case 2 is DCP:", prob.is_dcp(), "(CVXPY refuses to solve it as a convex problem)")
    try:
        prob.solve()
    except cp.error.DCPError as e:
        print("  CVXPY error:", str(e).splitlines()[0])


def solve_case2_multistart(n_starts=200, seed=0):
    """Local solver (SLSQP) from many random starts. No guarantee of the global maximum."""
    rng = np.random.default_rng(seed)
    cons = [{"type": "ineq", "fun": lambda p: capacity - demand_2(p)},
            {"type": "ineq", "fun": lambda p: demand_2(p)}]
    bounds = list(zip(p_min, p_max))
    found = []
    for _ in range(n_starts):
        x0 = rng.uniform(p_min, p_max)
        for _ in range(500):  # draw until the start is feasible (if possible)
            if np.all(demand_2(x0) <= capacity) and np.all(demand_2(x0) >= 0):
                break
            x0 = rng.uniform(p_min, p_max)
        r = minimize(lambda p: -revenue_2(p), x0, bounds=bounds, constraints=cons, method="SLSQP")
        feasible = np.all(demand_2(r.x) <= capacity + 1e-6) and np.all(demand_2(r.x) >= -1e-6)
        if feasible and np.all(r.x >= p_min - 1e-6) and np.all(r.x <= p_max + 1e-6):
            found.append((-r.fun, r.x))
    found.sort(key=lambda t: -t[0])
    return found


# ---------------------------------------------------------------- case 3: restored convex model
def solve_case3():
    p = cp.Variable(3, nonneg=True)
    demand = a3 - B3 @ p
    revenue = a3 @ p - cp.quad_form(p, cp.psd_wrap(B3_sym))
    cons = [p <= p_max, p >= p_min, demand <= capacity, demand >= 0]
    prob = cp.Problem(cp.Maximize(revenue), cons)
    print("Case 3 is DCP:", prob.is_dcp())
    prob.solve()
    return p.value, prob.value, prob.status


# ---------------------------------------------------------------- convexity checks
def check_convexity(p_opt1, best2):
    print("\n=== Hessian check of the REVENUE function ===")
    H1 = hessian_1()
    print("Case 1: H = -(B+B^T) is constant. Eigenvalues:", np.linalg.eigvalsh(H1))
    print("  all < 0  ->  revenue is strictly concave, so -revenue is convex.")
    worst = None
    for pt in [p_min, (p_min + p_max) / 2, p_max, best2]:
        ev = np.linalg.eigvalsh(hessian_2(pt))
        if worst is None or ev.max() > worst[0]:
            worst = (ev.max(), pt, ev)
    print("Case 2: H = -(B+B^T) + diag(6 c p) depends on p. Checked at 4 points in the price box.")
    print(f"  largest eigenvalue seen: {worst[0]:.2f} at p = {worst[1]}  ->  H is not negative definite,")
    print("  so revenue is neither concave nor convex there. Maximizing it is NOT a convex problem.")
    print("Case 3: H = -(B3+B3^T) is constant again. Eigenvalues:", np.linalg.eigvalsh(hessian_3()))
    print("  all < 0  ->  concave again.")
    return worst[0]


# ---------------------------------------------------------------- plots
def slice_curve(rev_fn, p_opt, i, grid):
    out = []
    for g in grid:
        p = p_opt.copy()
        p[i] = g
        out.append(rev_fn(p))
    return np.array(out)


def make_plots(p1, p2, p3):
    i = 2  # Premium product, other prices held at each case's optimum
    grid = np.linspace(0, p_max[i], 300)
    cases = [("Case 1: original (concave revenue)", revenue_1, p1, "tab:blue"),
             ("Case 2: non-convex (cubic term)", revenue_2, p2, "tab:red"),
             ("Case 3: restored convex (linearized term)", revenue_3, p3, "tab:green")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, (title, fn, popt, col) in zip(axes, cases):
        y = slice_curve(fn, popt, i, grid)
        ax.plot(grid, y, color=col, lw=2)
        ax.axvline(popt[i], color="k", ls="--", lw=1, label=f"price at optimum = {popt[i]:.2f}")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(f"price of {names[i]}")
        ax.set_ylabel("total revenue")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.suptitle("Price vs revenue (price of Premium varies, other prices fixed at the optimum of each case; synthetic data)")
    fig.tight_layout()
    fig.savefig("images/price_vs_revenue_3cases.png", dpi=140)
    plt.close(fig)

    # one overlay for direct comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for (title, fn, popt, col) in cases:
        ax.plot(grid, slice_curve(fn, popt, i, grid), color=col, lw=2, label=title.split(":")[0])
    ax.set_xlabel(f"price of {names[i]}")
    ax.set_ylabel("total revenue")
    ax.set_title("Overlay of the three cases (synthetic data)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("images/overlay.png", dpi=140)
    plt.close(fig)

    # case 2: show the non-convex shape with a 2D slice over two prices
    g1 = np.linspace(p_min[0], p_max[0], 120)
    g2 = np.linspace(p_min[1], p_max[1], 120)
    G1, G2 = np.meshgrid(g1, g2)
    Z = np.zeros_like(G1)
    for r in range(G1.shape[0]):
        for c in range(G1.shape[1]):
            p = p2.copy(); p[0] = G1[r, c]; p[1] = G2[r, c]
            Z[r, c] = revenue_2(p)
    fig, ax = plt.subplots(figsize=(7, 5))
    cs = ax.contourf(G1, G2, Z, levels=25, cmap="viridis")
    fig.colorbar(cs, label="revenue")
    ax.plot(p2[0], p2[1], "r*", ms=14, label="best local optimum found")
    ax.set_xlabel(f"price of {names[0]}")
    ax.set_ylabel(f"price of {names[1]}")
    ax.set_title("Case 2 revenue surface (price of Premium fixed)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("images/case2_surface.png", dpi=140)
    plt.close(fig)


def main():
    print("Synthetic data: 3 products, made-up numbers.\n")
    p1, r1, s1 = solve_case1()
    print(f"  status={s1}  prices={p1}  revenue={r1:.2f}  demand={demand_1(p1)}\n")

    try_case2_in_cvxpy()
    found = solve_case2_multistart()
    r2, p2 = found[0]
    distinct = sorted({round(float(v), 1) for v, _ in found}, reverse=True)
    print(f"  SLSQP multistart ({len(found)} feasible runs): best revenue={r2:.2f} at prices={p2}")
    print(f"  distinct local revenues found (rounded to 0.1): {distinct[:6]}")
    print(f"  demand at best point={demand_2(p2)}\n")

    p3, r3, s3 = solve_case3()
    print(f"  status={s3}  prices={p3}  revenue={r3:.2f}  demand={demand_3(p3)}")

    check_convexity(p1, p2)
    make_plots(p1, p2, p3)
    print("\nSaved plots to images/.")

    print("\nSummary table (synthetic data)")
    print(f"{'case':28s}{'prices':32s}{'revenue':>10s}")
    print(f"{'1 original (convex)':28s}{str(p1.round(2)):32s}{r1:10.2f}")
    print(f"{'2 non-convex (local best)':28s}{str(p2.round(2)):32s}{r2:10.2f}")
    print(f"{'3 restored convex':28s}{str(p3.round(2)):32s}{r3:10.2f}")


if __name__ == "__main__":
    main()
