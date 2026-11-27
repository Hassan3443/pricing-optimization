"""Plots written to images/."""
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pricing.data_model import (demand_1, demand_2, demand_3, feasible, names, p_max, p_min, revenue_1, revenue_2, revenue_3)


os.makedirs("images", exist_ok=True)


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
    i = 2                                  # third product varies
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
    fig.suptitle(f"Revenue vs price of {names[i]}. Same slice in all panels: {names[0]} = {base[0]:.2f}, "
                 f"{names[1]} = {base[1]:.2f}. Grey = infeasible (capacity or demand >= 0). Demand fitted from real data (UCI Online Retail).", fontsize=10)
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
