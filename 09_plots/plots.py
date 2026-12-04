"""Plots written to images/."""
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import (B, c, demand_1, demand_2, demand_3, feasible, names, p_max, p_min, revenue_1, revenue_2, revenue_3)


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES_DIR = os.path.join(ROOT, "images")
os.makedirs(IMAGES_DIR, exist_ok=True)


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
    i = 0                                  # Retrospot varies: the only product whose own second derivative of R2 changes sign on the box (see third panel)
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
        ax.set_xlim(p_min[i], p_max[i] + 0.1)
        ax.set_ylim(lo - pad, hi + pad)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower center")
    axes[0].set_ylabel("total revenue")
    others = [k for k in range(3) if k != i]
    fig.suptitle(f"Revenue vs price of {names[i]}. Same slice in all panels: {names[others[0]]} = {base[others[0]]:.2f}, "
                 f"{names[others[1]]} = {base[others[1]]:.2f}. Grey = infeasible (capacity or demand >= 0). Demand fitted from real data (UCI Online Retail).", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(IMAGES_DIR, "price_vs_revenue_3cases.png"), dpi=140)
    plt.close(fig)

    # case 2 vs case 3 on the same slice, and the concavity counterexample
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 4.6))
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
    ax2.set_ylim(min(seg.min(), chord.min()) - 0.5, max(seg.max(), chord.max()) + 0.5)
    ax2.set_ylabel("revenue")
    ax2.set_title("Counterexample to concavity (x, y and the midpoint are feasible)")
    ax2.title.set_fontsize(10)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    # third panel: second derivative of R2 in the own price, d2R2/dp_i^2 = -2 B_ii + 6 c_i p_i, for every product.
    # It is the diagonal of the Hessian. If it is > 0 somewhere, R2 is not concave there.
    colors = ["tab:red", "tab:purple", "tab:brown"]
    for k in range(3):
        g = np.linspace(p_min[k], p_max[k], 200)
        ax3.plot(g, -2 * B[k, k] + 6 * c[k] * g, color=colors[k], lw=2, label=names[k])
        if 6 * c[k] * p_max[k] > 2 * B[k, k]:
            z = 2 * B[k, k] / (6 * c[k])
            ax3.plot(z, 0, "ko", ms=5)
            ax3.annotate(f"{z:.2f}", (z, 0), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax3.axhline(0, color="k", lw=1)
    ax3.set_xlabel("own price")
    ax3.set_ylabel("d2 R2 / dp_i^2 (diagonal of the Hessian)")
    ax3.set_title("Own second derivative of R2 (above 0 = not concave)", fontsize=10)
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMAGES_DIR, "case2_vs_case3_and_counterexample.png"), dpi=140)
    plt.close(fig)
