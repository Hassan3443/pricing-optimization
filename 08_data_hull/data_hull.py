"""Convex hull analysis of the real data points (member 5).

Two hulls, both built from the real weekly observations in data/weekly_prices_quantities.csv:
  * per product, the hull of the (price, weekly quantity) points in 2D;
  * the hull of the weekly price vectors (3 prices at once) in 3D.
Only weeks WITH a sale are used (in the other weeks the price is imputed, see prepare_data.py).
HONEST NOTE: this test is weak. The data has only 3 to 4 price levels and the 2D hulls are wide (quantity up to about
400 per week in a few weeks) and include points with very small quantities, so almost any solution lands inside.
It shows the model solution is not far outside the observed price range. It is NOT a validation of the demand model.
The 3D price hull is used in main.py as an optional convex trust region (linear constraints) for case 3.
"""
import csv
import os

import matplotlib
import numpy as np
from scipy.spatial import ConvexHull, Delaunay

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import a, B, names

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEEKLY_FILE = os.path.join(ROOT, "data", "weekly_prices_quantities.csv")
IMAGES_DIR = os.path.join(ROOT, "images")


def load_weekly(path=WEEKLY_FILE):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    prices = np.array([[float(r[f"price_{n}"]) for n in names] for r in rows])
    qty = np.array([[float(r[f"qty_{n}"]) for n in names] for r in rows])
    sold = np.array([[int(r[f"sold_{n}"]) for n in names] for r in rows]).astype(bool)
    return prices, qty, sold


def inside_hull(points, query, tol=1e-9):
    """True if `query` lies in the convex hull of `points` (Delaunay triangulation of the hull vertices)."""
    hull = ConvexHull(points)
    tri = Delaunay(points[hull.vertices])
    return bool(tri.find_simplex(query, tol=tol) >= 0)


def hull_2d(prices, qty, i, sold=None):
    m = np.ones(len(prices), bool) if sold is None else sold[:, i]
    pts = np.unique(np.column_stack([prices[m, i], qty[m, i]]), axis=0)
    return pts, ConvexHull(pts)


def hull_analysis(solutions):
    """solutions: {label: (price vector, demand vector)}. Prints the hull facts and the inside/outside checks."""
    prices, qty, sold = load_weekly()
    print("\n=== Convex hull of the real data points ===")
    print(f"Data: {len(prices)} weekly observations (UCI Online Retail, UK, tissue boxes). 2D hulls use weeks with a sale only,")
    print("  distinct points. The test is weak (see the module note): the 2D hulls are wide and contain near-zero quantities.")
    for i, n in enumerate(names):
        pts, h = hull_2d(prices, qty, i, sold)
        m = sold[:, i]
        print(f"  {n}: {m.sum()} weeks with a sale, {len(pts)} distinct (price, quantity) points, {len(h.vertices)} hull vertices, "
              f"price {prices[m, i].min():.2f} to {prices[m, i].max():.2f}, "
              f"weekly quantity {qty[m, i].min():.0f} to {qty[m, i].max():.0f}")
    allsold = sold.all(axis=1)
    up = np.unique(prices[allsold], axis=0)
    h3 = ConvexHull(up)
    print(f"  Price vectors (weeks where all 3 products sold: {allsold.sum()}): {len(up)} distinct combinations, "
          f"{len(h3.vertices)} hull vertices")
    print("  Is each model solution inside the data hull?")
    for label, (p, d) in solutions.items():
        in3 = inside_hull(up, p)
        in2 = [inside_hull(hull_2d(prices, qty, i, sold)[0], np.array([p[i], d[i]])) for i in range(len(names))]
        print(f"    {label}: price vector inside 3D price hull: {in3}; (price, demand) inside 2D hull per product: "
              + ", ".join(f"{n} {ok}" for n, ok in zip(names, in2)))
    return price_hull_constraints()


def price_hull_constraints():
    """Linear constraints A p + b <= 0 describing the 3D hull of weekly price vectors (weeks where all 3 sold)."""
    prices, _, sold = load_weekly()
    up = np.unique(prices[sold.all(axis=1)], axis=0)
    eq = ConvexHull(up).equations
    return eq[:, :3], eq[:, 3]


def plot_hulls(solutions):
    prices, qty, sold = load_weekly()
    os.makedirs(IMAGES_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, len(names), figsize=(15, 4.6))
    grid = np.linspace(prices.min(), prices.max(), 100)
    colors = {"case 1": "tab:blue", "case 2": "tab:red", "case 3": "tab:green"}
    for i, (ax, n) in enumerate(zip(axes, names)):
        pts, h = hull_2d(prices, qty, i, sold)
        ax.scatter(prices[sold[:, i], i], qty[sold[:, i], i], s=22, color="0.35", alpha=0.7, label="weeks with a sale (real)")
        ring = pts[np.append(h.vertices, h.vertices[0])]
        ax.fill(ring[:, 0], ring[:, 1], color="tab:orange", alpha=0.12)
        ax.plot(ring[:, 0], ring[:, 1], color="tab:orange", lw=1.8, label="convex hull (weeks with a sale)")
        ax.plot(grid, a[i] - B[i, i] * grid, "k--", lw=1.2, label="fitted line (own price)")
        for label, (p, d) in solutions.items():
            ax.plot(p[i], d[i], "o", ms=8, color=colors[label], label=f"{label} solution")
        ax.set_title(f"{n} tissue box", fontsize=11)
        ax.set_xlabel("list price (GBP)")
        ax.set_ylabel("units sold per week")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Real data: weekly price vs quantity (weeks with a sale), convex hull, and where each solution falls. "
                 "The test is weak (UCI Online Retail, UK)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(IMAGES_DIR, "data_convex_hull.png"), dpi=140)
    plt.close(fig)
