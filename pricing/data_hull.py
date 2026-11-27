"""Convex hull analysis of the real data points (member 5).

Two hulls, both built from the real weekly observations in data/weekly_prices_quantities.csv:
  * per product, the hull of the (price, weekly quantity) points in 2D;
  * the hull of the weekly price vectors (3 prices at once) in 3D.
A model solution inside the hull is an interpolation between observed situations. Outside, it is an extrapolation.
"""
import csv
import os

import matplotlib
import numpy as np
from scipy.spatial import ConvexHull, Delaunay

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pricing.data_model import a, B, names

WEEKLY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "weekly_prices_quantities.csv")


def load_weekly(path=WEEKLY_FILE):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    prices = np.array([[float(r[f"price_{n}"]) for n in names] for r in rows])
    qty = np.array([[float(r[f"qty_{n}"]) for n in names] for r in rows])
    return prices, qty


def inside_hull(points, query, tol=1e-9):
    """True if `query` lies in the convex hull of `points` (Delaunay triangulation of the hull vertices)."""
    hull = ConvexHull(points)
    tri = Delaunay(points[hull.vertices])
    return bool(tri.find_simplex(query, tol=tol) >= 0)


def hull_2d(prices, qty, i):
    pts = np.unique(np.column_stack([prices[:, i], qty[:, i]]), axis=0)
    return pts, ConvexHull(pts)


def hull_analysis(solutions):
    """solutions: {label: (price vector, demand vector)}. Prints the hull facts and the inside/outside checks."""
    prices, qty = load_weekly()
    print("\n=== Convex hull of the real data points ===")
    print(f"Data: {len(prices)} weekly observations (UCI Online Retail, UK, tissue boxes). Hulls use the distinct points.")
    for i, n in enumerate(names):
        pts, h = hull_2d(prices, qty, i)
        print(f"  {n}: {len(pts)} distinct (price, quantity) points, {len(h.vertices)} hull vertices, "
              f"hull area {h.volume:.1f}, price {prices[:, i].min():.2f} to {prices[:, i].max():.2f}, "
              f"weekly quantity {qty[:, i].min():.0f} to {qty[:, i].max():.0f}")
    up = np.unique(prices, axis=0)
    h3 = ConvexHull(up)
    print(f"  Price vectors: {len(up)} distinct weekly combinations of the 3 prices, {len(h3.vertices)} hull vertices, "
          f"hull volume {h3.volume:.3f}")
    print("  Is each model solution inside the data hull?")
    for label, (p, d) in solutions.items():
        in3 = inside_hull(up, p)
        in2 = [inside_hull(hull_2d(prices, qty, i)[0], np.array([p[i], d[i]])) for i in range(len(names))]
        print(f"    {label}: price vector inside 3D price hull: {in3}; (price, demand) inside 2D hull per product: "
              + ", ".join(f"{n} {ok}" for n, ok in zip(names, in2)))
    return up


def plot_hulls(solutions):
    prices, qty = load_weekly()
    os.makedirs("images", exist_ok=True)
    fig, axes = plt.subplots(1, len(names), figsize=(15, 4.6))
    grid = np.linspace(prices.min(), prices.max(), 100)
    colors = {"case 1": "tab:blue", "case 2": "tab:red", "case 3": "tab:green"}
    for i, (ax, n) in enumerate(zip(axes, names)):
        pts, h = hull_2d(prices, qty, i)
        ax.scatter(prices[:, i], qty[:, i], s=22, color="0.35", alpha=0.7, label="weekly data (real)")
        ring = pts[np.append(h.vertices, h.vertices[0])]
        ax.fill(ring[:, 0], ring[:, 1], color="tab:orange", alpha=0.12)
        ax.plot(ring[:, 0], ring[:, 1], color="tab:orange", lw=1.8, label="convex hull of the data")
        ax.plot(grid, a[i] - B[i, i] * grid, "k--", lw=1.2, label="fitted line (own price)")
        for label, (p, d) in solutions.items():
            ax.plot(p[i], d[i], "o", ms=8, color=colors[label], label=f"{label} solution")
        ax.set_title(f"{n} tissue box", fontsize=11)
        ax.set_xlabel("list price (GBP)")
        ax.set_ylabel("units sold per week")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Real data: weekly price vs quantity, convex hull of the points, and where each case's solution falls "
                 "(UCI Online Retail, UK)", fontsize=10)
    fig.tight_layout()
    fig.savefig("images/data_convex_hull.png", dpi=140)
    plt.close(fig)
