"""Pricing Optimization with CVXPY (Project 1 of the Convex Optimization project ideas).

Three cases are compared:
  1. Original: linear demand. Revenue is concave, so maximizing it is a convex problem.
  2. Non-convex: a quadratic term is added to demand. Revenue gets a cubic term and an
     indefinite Hessian.
  3. Restored convex: the quadratic term is replaced by its tangent line at a reference
     price p0. This is an APPROXIMATION of case 2, not the same problem.

ALL DATA IS SYNTHETIC. The numbers are made up for the exercise and do not come from a real shop.
"""
import os
import warnings

import numpy as np
import cvxpy as cp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

np.set_printoptions(precision=3, suppress=True)
os.makedirs("images", exist_ok=True)

# ---------------------------------------------------------------- synthetic data
# 3 products. Demand of product i (case 1):  d_i(p) = a_i - sum_j B_ij p_j
# Diagonal of B = own-price effect. The small POSITIVE off-diagonal entries mean that a higher
# price of product j LOWERS demand for product i: the products are (weak) complements,
# like items that are bought together.
names = ["Basic", "Standard", "Premium"]
a = np.array([120.0, 100.0, 80.0])          # base demand (units) at price 0
B = np.array([[3.0, 0.5, 0.2],
              [0.4, 2.5, 0.3],
              [0.1, 0.2, 2.0]])
cost = np.array([5.0, 8.0, 12.0])           # unit cost
min_margin = 0.20                           # price must be at least cost * 1.2
p_min = cost * (1 + min_margin)
p_max = np.array([30.0, 35.0, 40.0])        # maximum price
capacity = np.array([60.0, 50.0, 40.0])     # max units per product

# Case 2 extra demand term: d_i += c_i * p_i^2. It makes the demand decline flatten at high
# prices (own-price slope -B_ii + 2 c_i p_i gets closer to zero). Chosen only to break convexity.
c = np.array([0.035, 0.03, 0.025])

B_sym = (B + B.T) / 2
assert np.all(np.linalg.eigvalsh(B_sym) > 0), "B_sym must be positive definite"

# Case 3: tangent line of c p^2 at p0:  c p^2 ~ c (2 p0 p - p0^2)
#   d3(p) = a3 - B3 p   with a3 = a - c p0^2 and B3 = B - diag(2 c p0)
p0 = (p_min + p_max) / 2                    # reference price: middle of the price range
a3 = a - c * p0**2
B3 = B - np.diag(2 * c * p0)
B3_sym = (B3 + B3.T) / 2
assert np.all(np.linalg.eigvalsh(B3_sym) > 0), "B3_sym must be positive definite (depends on p0)"


# ---------------------------------------------------------------- model functions
def demand_1(p): return a - B @ p
def demand_2(p): return a - B @ p + c * p**2
def demand_3(p): return a3 - B3 @ p


def rev(demand_fn):
    return lambda p: p @ demand_fn(p)


revenue_1, revenue_2, revenue_3 = rev(demand_1), rev(demand_2), rev(demand_3)


def hessian_1(): return -(B + B.T)
def hessian_2(p): return -(B + B.T) + np.diag(6 * c * p)
def hessian_3(): return -(B3 + B3.T)


def feasible(p, demand_fn, tol=1e-6):
    d = demand_fn(p)
    return bool(np.all(p >= p_min - tol) and np.all(p <= p_max + tol)
                and np.all(d <= capacity + tol) and np.all(d >= -tol))


def active_constraints(p, demand_fn, tol=1e-3):
    d = demand_fn(p)
    out = [f"capacity {n}" for n, x, cap in zip(names, d, capacity) if abs(x - cap) < tol]
    out += [f"min price {n}" for n, x, lo in zip(names, p, p_min) if abs(x - lo) < tol]
    out += [f"max price {n}" for n, x, hi in zip(names, p, p_max) if abs(x - hi) < tol]
    return out or ["none"]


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
    slopes_ok = bool(np.all(-np.diag(B) + 2 * c * p_max <= 1e-12) and np.all(demand_2(p_max) > 0))
    assert slopes_ok, "demand >= 0 redundancy check failed"
    try:
        prob.solve()
    except cp.error.DCPError as e:
        print("  CVXPY refuses to solve it:", " ".join(str(e).split())[:110], "...")


def solve_case2_multistart(n_starts=200, seed=0):
    """Local solver (SLSQP) from many random feasible starts. No guarantee of the global maximum."""
    rng = np.random.default_rng(seed)
    cons = [{"type": "ineq", "fun": lambda p: capacity - demand_2(p)},
            {"type": "ineq", "fun": lambda p: demand_2(p)}]
    bounds = list(zip(p_min, p_max))
    found, n_fail = [], 0
    for _ in range(n_starts):
        x0 = rng.uniform(p_min, p_max)
        for _ in range(500):  # draw until the start is feasible
            if feasible(x0, demand_2):
                break
            x0 = rng.uniform(p_min, p_max)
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


# ---------------------------------------------------------------- case 3: restored convex (approximation)
def solve_case3():
    p = cp.Variable(3)
    demand = a3 - B3 @ p
    revenue = a3 @ p - cp.quad_form(p, B3_sym)
    cons = [p <= p_max, p >= p_min, demand <= capacity, demand >= 0]
    prob = cp.Problem(cp.Maximize(revenue), cons)
    print("Case 3 is DCP:", prob.is_dcp())
    prob.solve()
    return p.value, prob.value, prob.status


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
    gap, x, y = find_concavity_counterexample()
    m = (x + y) / 2
    print("  Explicit counterexample to concavity (all three points feasible):")
    print(f"    x = {x}  R2 = {revenue_2(x):.1f}")
    print(f"    y = {y}  R2 = {revenue_2(y):.1f}")
    print(f"    chord value (R2(x)+R2(y))/2 = {(revenue_2(x) + revenue_2(y)) / 2:.1f}, R2(midpoint) = {revenue_2(m):.1f}")
    print(f"    midpoint is {gap:.1f} BELOW the chord, so R2 is not concave.")
    print("Case 3: H = -(B3+B3^T), constant. Eigenvalues:", np.linalg.eigvalsh(hessian_3()))
    print("  all < 0  ->  R3 is concave. This depends on p0: a p0 near p_max would break it (the assert checks it).")
    return x, y


def validate_case3(p2, r2, p3, r3):
    print("\n=== Case 3 is an approximation of case 2 ===")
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


# ---------------------------------------------------------------- plots
def slice_values(fn, base, i, grid):
    out = []
    for g in grid:
        p = base.copy()
        p[i] = g
        out.append(fn(p))
    return np.array(out)


def feasible_mask(demand_fn, base, i, grid):
    out = []
    for g in grid:
        p = base.copy()
        p[i] = g
        out.append(feasible(p, demand_fn))
    return np.array(out)


def shade_infeasible(ax, grid, mask):
    """Shade grid cells where the slice is infeasible."""
    start = None
    for k, ok in enumerate(list(mask) + [True]):
        if not ok and start is None:
            start = k
        if ok and start is not None:
            lo = grid[max(start - 1, 0)] if start > 0 else grid[0]
            hi = grid[k - 1] if k - 1 < len(grid) else grid[-1]
            ax.axvspan(lo, hi, color="0.85", zorder=0)
            start = None


def make_plots(p1, p2, p3, cx, cy):
    i = 2                                  # Premium varies
    base = p3.copy()                       # the other two prices are the same in all three panels
    grid = np.linspace(p_min[i], p_max[i], 300)
    cases = [("Case 1: concave revenue", revenue_1, demand_1, "tab:blue"),
             ("Case 2: indefinite Hessian", revenue_2, demand_2, "tab:red"),
             ("Case 3: concave again (approximation)", revenue_3, demand_3, "tab:green")]
    curves = [slice_values(fn, base, i, grid) for _, fn, _, _ in cases]
    lo = min(cv.min() for cv in curves)
    hi = max(cv.max() for cv in curves)
    pad = 0.05 * (hi - lo)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (title, fn, dfn, col), y in zip(axes, cases, curves):
        mask = feasible_mask(dfn, base, i, grid)
        shade_infeasible(ax, grid, mask)
        ax.plot(grid, y, color=col, lw=2)
        if mask.any():
            k = int(np.argmax(np.where(mask, y, -np.inf)))
            ax.plot(grid[k], y[k], "ko", ms=6, label=f"best feasible on this slice: price {grid[k]:.1f}")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(f"price of {names[i]}")
        ax.set_xlim(p_min[i], p_max[i] + 0.8)
        ax.set_ylim(lo - pad, hi + pad)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower center")
    axes[0].set_ylabel("total revenue")
    fig.suptitle(f"Revenue vs price of {names[i]}. Same slice in all panels: Basic = {base[0]:.1f}, "
                 f"Standard = {base[1]:.1f}. Grey = infeasible (capacity or demand >= 0). Synthetic data.", fontsize=10)
    fig.tight_layout()
    fig.savefig("images/price_vs_revenue_3cases.png", dpi=140)
    plt.close(fig)

    # case 2 vs case 3 on the same slice, and the concavity counterexample
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(grid, curves[1], color="tab:red", lw=2, label="R2 (true, non-convex)")
    ax1.plot(grid, curves[2], color="tab:green", lw=2, ls="--", label="R3 (tangent approximation)")
    ax1.fill_between(grid, curves[2], curves[1], color="tab:orange", alpha=0.25,
                     label="gap R2 - R3 = sum c p (p - p0)^2")
    ax1.set_xlabel(f"price of {names[i]}")
    ax1.set_ylabel("revenue")
    ax1.set_title("Case 2 vs case 3 on the same slice")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    t = np.linspace(0, 1, 100)
    seg = np.array([revenue_2((1 - s) * cx + s * cy) for s in t])
    chord = (1 - t) * revenue_2(cx) + t * revenue_2(cy)
    ax2.plot(t, seg, color="tab:red", lw=2, label="R2 along the segment x -> y")
    ax2.plot(t, chord, "k--", lw=1.5, label="straight line between R2(x) and R2(y)")
    ax2.set_xlabel("position on segment (0 = x, 1 = y)")
    ax2.set_ylabel("revenue")
    ax2.set_title("Counterexample to concavity (x, y and the midpoint are feasible)")
    ax2.title.set_fontsize(10)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("images/case2_vs_case3_and_counterexample.png", dpi=140)
    plt.close(fig)


def main():
    print("Synthetic data: 3 products, made-up numbers.\n")
    p1, r1, s1 = solve_case1()
    print(f"  status={s1}  prices={p1}  revenue={r1:.2f}  demand={demand_1(p1)}")
    print("  active constraints:", active_constraints(p1, demand_1), "\n")

    try_case2_in_cvxpy()
    found, n_fail = solve_case2_multistart()
    r2, p2 = found[0]
    spread = max(np.max(np.abs(x - p2)) for _, x in found)
    print(f"  SLSQP multistart: {len(found)} feasible converged runs, {n_fail} rejected")
    print(f"  best revenue={r2:.2f} at prices={p2}; largest price difference between runs = {spread:.3f}")
    print(f"  demand at best point={demand_2(p2)}  (d >= 0 is slack: {bool(np.all(demand_2(p2) > 1e-3))})")
    print("  active constraints:", active_constraints(p2, demand_2))
    rg, pg = grid_check_case2()
    print(f"  grid check (61^3 points): best revenue={rg:.2f} at prices={pg}\n")

    p3, r3, s3 = solve_case3()
    print(f"  status={s3}  prices={p3}  revenue(model 3)={r3:.2f}  demand={demand_3(p3)}")
    print("  active constraints:", active_constraints(p3, demand_3))

    cx, cy = check_convexity(p2)
    true3 = validate_case3(p2, r2, p3, r3)
    make_plots(p1, p2, p3, cx, cy)
    print("\nSaved plots to images/.")

    print("\nSummary (synthetic data)")
    print(f"{'case':44s}{'prices':26s}{'revenue':>9s}")
    print(f"{'1 original (own model)':44s}{str(p1.round(2)):26s}{r1:9.2f}")
    print(f"{'2 non-convex, local best (true model)':44s}{str(p2.round(2)):26s}{r2:9.2f}")
    print(f"{'3 restored, model value':44s}{str(p3.round(2)):26s}{r3:9.2f}")
    print(f"{'3 restored, prices evaluated in true model 2':44s}{str(p3.round(2)):26s}{true3:9.2f}")


if __name__ == "__main__":
    main()
