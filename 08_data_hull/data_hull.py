"""Convex hull analysis of the real data points.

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
    prices = []
    qty = []
    sold = []

    for row in rows:
        p_row = [float(row[f"price_{n}"]) for n in names]
        q_row = [float(row[f"qty_{n}"]) for n in names]
        s_row = [int(row[f"sold_{n}"]) for n in names]
        prices.append(p_row)
        qty.append(q_row)
        sold.append(s_row)

    return np.array(prices), np.array(qty), np.array(sold, dtype=bool)

def inside_hull(points, query, tol=1e-9):
    """True if `query` lies in the convex hull of `points` (Delaunay triangulation of the hull vertices)."""
    hull = ConvexHull(points)
    tri = Delaunay(points[hull.vertices])
    return bool(tri.find_simplex(query, tol=tol) >= 0)

def hull_2d(prices, qty, i, sold=None):
    """Build the 2D convex hull of distinct (price, quantity) points for product i."""
    if sold is None:
        mask = np.ones(len(prices), dtype=bool)
    else:
        mask = sold[:, i]

    points = np.column_stack([prices[mask, i], qty[mask, i]])
    unique_pts = np.unique(points, axis=0)
    return unique_pts, ConvexHull(unique_pts)

def hull_analysis(solutions):
    """solutions: {label: (price vector, demand vector)}. Prints the hull facts and the inside/outside checks."""
    prices, qty, sold = load_weekly()
    print("\n=== Convex hull of the real data points ===")
    print(f"Data: {len(prices)} weekly observations (UCI Online Retail, UK, tissue boxes). 2D hulls use weeks with a sale only,")
    print("  distinct points. The test is weak (see the module note): the 2D hulls are wide and contain near-zero quantities.")
    for i, n in enumerate(names):
        pts, h = hull_2d(prices, qty, i, sold)
        mask = sold[:, i]
        p_min_obs = prices[mask, i].min()
        p_max_obs = prices[mask, i].max()
        q_min_obs = qty[mask, i].min()
        q_max_obs = qty[mask, i].max()

        print(
            f"  {n}: {mask.sum()} selling weeks, {len(pts)} distinct points, "
            f"{len(h.vertices)} hull vertices, price {p_min_obs:.2f} to {p_max_obs:.2f}, "
            f"qty {q_min_obs:.0f} to {q_max_obs:.0f}"
        )

    # 3D price hull using weeks where all 3 products had sales
    all_sold = sold.all(axis=1)
    unique_prices = np.unique(prices[all_sold], axis=0)
    hull_3d = ConvexHull(unique_prices)
    print(
        f"  3D Price vectors ({all_sold.sum()} weeks): "
        f"{len(unique_prices)} distinct combinations, {len(hull_3d.vertices)} hull vertices"
    )

    print("  Is each model solution inside the data hull?")
    for label, (p, d) in solutions.items():
        in_3d = inside_hull(unique_prices, p)
        in_2d_parts = []
        for i, n in enumerate(names):
            pts_i, _ = hull_2d(prices, qty, i, sold)
            ok = inside_hull(pts_i, np.array([p[i], d[i]]))
            in_2d_parts.append(f"{n}: {ok}")
        print(f"    {label}: inside 3D price hull = {in_3d} | 2D hulls -> {', '.join(in_2d_parts)}")

    return price_hull_constraints()

def price_hull_constraints():
    """Linear constraints A p + b <= 0 describing the 3D hull of weekly price vectors (weeks where all 3 sold)."""
    prices, _, sold = load_weekly()
    unique_prices = np.unique(prices[sold.all(axis=1)], axis=0)
    eq = ConvexHull(unique_prices).equations
    return eq[:, :3], eq[:, 3]

def plot_hulls(solutions):
    """Plot 2D (price, quantity) convex hulls and model solutions for each product."""
    prices, qty, sold = load_weekly()
    os.makedirs(IMAGES_DIR, exist_ok=True)

    fig, axes = plt.subplots(1, len(names), figsize=(15, 4.6))
    price_grid = np.linspace(prices.min(), prices.max(), 100)
    colors = {"case 1": "tab:blue", "case 2": "tab:red", "case 3": "tab:green"}

    for i in range(len(names)):
        ax = axes[i]
        n = names[i]
        pts, h = hull_2d(prices, qty, i, sold)

        # Scatter real selling weeks
        ax.scatter(
            prices[sold[:, i], i],
            qty[sold[:, i], i],
            s=22,
            color="0.35",
            alpha=0.7,
            label="weeks with a sale (real)",
        )

        # Close the polygon loop for plotting the convex hull
        loop_indices = np.append(h.vertices, h.vertices[0])
        ring = pts[loop_indices]
        ax.fill(ring[:, 0], ring[:, 1], color="tab:orange", alpha=0.12)
        ax.plot(ring[:, 0], ring[:, 1], color="tab:orange", lw=1.8, label="convex hull")

        # Plot fitted linear demand curve
        ax.plot(price_grid, a[i] - B[i, i] * price_grid, "k--", lw=1.2, label="fitted line (own price)")

        # Plot optimal solutions for all 3 cases
        for label, (p, d) in solutions.items():
            ax.plot(p[i], d[i], "o", ms=8, color=colors[label], label=f"{label} solution")

        ax.set_title(f"{n} tissue box", fontsize=11)
        ax.set_xlabel("list price (GBP)")
        ax.set_ylabel("units sold per week")
        ax.grid(alpha=0.3)

    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle(
        "Real data: weekly price vs quantity, convex hull, and model solutions (UCI Online Retail, UK)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(IMAGES_DIR, "data_convex_hull.png"), dpi=140)
    plt.close(fig)