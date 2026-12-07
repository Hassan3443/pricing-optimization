import os
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import (
    B, c, names, p_min, p_max, feasible,
    demand_1, demand_2, demand_3,
    revenue_1, revenue_2, revenue_3
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES_DIR = os.path.join(ROOT, "images")
os.makedirs(IMAGES_DIR, exist_ok=True)


def evaluate_slice(fn, base_p, idx, grid):
    vals = []
    for val in grid:
        p = base_p.copy()
        p[idx] = val
        vals.append(fn(p))
    return np.array(vals)


def make_plots(p3, cx, cy):
    idx = 0
    base = p3.copy()
    grid = np.linspace(p_min[idx], p_max[idx], 300)

    cases = [
        ("Case 1: concave revenue", revenue_1, demand_1, "tab:blue"),
        ("Case 2: indefinite Hessian", revenue_2, demand_2, "tab:red"),
        ("Case 3: concave again (approximation)", revenue_3, demand_3, "tab:green"),
    ]

    curves = [evaluate_slice(r_fn, base, idx, grid) for _, r_fn, _, _ in cases]
    y_min = min(cv.min() for cv in curves)
    y_max = max(cv.max() for cv in curves)
    pad = 0.05 * (y_max - y_min)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (title, _, d_fn, color), rev in zip(axes, cases, curves):
        is_feas = evaluate_slice(lambda p: feasible(p, d_fn), base, idx, grid).astype(bool)

        ax.fill_between(grid, y_min - pad, y_max + pad, where=~is_feas, color="0.85", zorder=0)
        ax.plot(grid, rev, color=color, lw=2)

        if is_feas.any():
            best_k = int(np.argmax(np.where(is_feas, rev, -np.inf)))
            ax.plot(grid[best_k], rev[best_k], "ko", ms=6, label=f"best feasible on this slice: price {grid[best_k]:.1f}")

        ax.set_title(title, fontsize=11)
        ax.set_xlabel(f"price of {names[idx]}")
        ax.set_xlim(p_min[idx], p_max[idx] + 0.1)
        ax.set_ylim(y_min - pad, y_max + pad)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower center")

    axes[0].set_ylabel("total revenue")
    others = [k for k in range(3) if k != idx]
    fig.suptitle(
        f"Revenue vs price of {names[idx]}. Same slice in all panels: "
        f"{names[others[0]]} = {base[others[0]]:.2f}, {names[others[1]]} = {base[others[1]]:.2f}. "
        "Grey = infeasible (capacity or demand >= 0). Demand fitted from real data (UCI Online Retail).",
        fontsize=10
    )
    fig.tight_layout()
    fig.savefig(os.path.join(IMAGES_DIR, "price_vs_revenue_3cases.png"), dpi=140)
    plt.close(fig)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 4.6))

    ax1.plot(grid, curves[1], color="tab:red", lw=2, label="R2 (true, non-convex)")
    ax1.plot(grid, curves[2], color="tab:green", lw=2, ls="--", label="R3 (tangent approximation)")
    ax1.fill_between(grid, curves[2], curves[1], color="tab:orange", alpha=0.25, label="gap R2 - R3 = sum c p (p - p0)^2")
    ax1.set_title("Case 2 vs case 3 on the same slice")
    ax1.set_xlabel(f"price of {names[idx]}")
    ax1.set_ylabel("revenue")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    t = np.linspace(0, 1, 100)
    seg = np.array([revenue_2((1 - s) * cx + s * cy) for s in t])
    chord = (1 - t) * revenue_2(cx) + t * revenue_2(cy)

    ax2.plot(t, seg, color="tab:red", lw=2, label="R2 along the segment x -> y")
    ax2.plot(t, chord, "k--", lw=1.5, label="straight line between R2(x) and R2(y)")
    ax2.set_title("Counterexample to concavity (x, y and the midpoint are feasible)", fontsize=10)
    ax2.set_xlabel("position on segment (0 = x, 1 = y)")
    ax2.set_ylabel("revenue")
    ax2.set_ylim(min(seg.min(), chord.min()) - 0.5, max(seg.max(), chord.max()) + 0.5)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    colors = ["tab:red", "tab:purple", "tab:brown"]
    for k in range(3):
        g = np.linspace(p_min[k], p_max[k], 200)
        d2 = -2 * B[k, k] + 6 * c[k] * g
        ax3.plot(g, d2, color=colors[k], lw=2, label=names[k])

        if 6 * c[k] * p_max[k] > 2 * B[k, k]:
            zero_pt = (2 * B[k, k]) / (6 * c[k])
            ax3.plot(zero_pt, 0, "ko", ms=5)
            ax3.annotate(f"{zero_pt:.2f}", (zero_pt, 0), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

    ax3.axhline(0, color="k", lw=1)
    ax3.set_title("Own second derivative of R2 (above 0 = not concave)", fontsize=10)
    ax3.set_xlabel("own price")
    ax3.set_ylabel("d2 R2 / dp_i^2 (diagonal of the Hessian)")
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(IMAGES_DIR, "case2_vs_case3_and_counterexample.png"), dpi=140)
    plt.close(fig)