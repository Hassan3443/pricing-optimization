"""Data and model (member 1): loads the data, demand and revenue functions, Hessians, feasibility.

The demand slopes come from real weekly data (UCI Online Retail), fitted by fit_demand.py.
Cost, capacity, max price, cross effects and the case 2 term are assumptions. See README.
They are stored in data/products.csv and loaded here.
"""
import csv
import os

import numpy as np

np.set_printoptions(precision=3, suppress=True)

# ---------------------------------------------------------------- data (real fit plus assumptions)
# 3 products. Demand of product i (case 1):  d_i(p) = a_i - sum_j B_ij p_j
# Diagonal of B = own-price effect. The small POSITIVE off-diagonal entries mean that a higher
# price of product j LOWERS demand for product i: the products are (weak) complements,
# like items that are bought together.
# The numbers live in data/products.csv (one row per product). Row i of B is the row of
# columns B_to_* : B[i][j] is the effect of the price of product j on the demand of product i.
# Demand of product i also has a base demand a_i, a unit cost, a minimum markup, a maximum
# price, a capacity and the case 2 quadratic term c_i.
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "products.csv")  # repo_root/data/products.csv


def load_data(path=DATA_FILE):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    names = [r["product"] for r in rows]
    col = lambda key: np.array([float(r[key]) for r in rows])
    B = np.array([[float(r[f"B_to_{n}"]) for n in names] for r in rows])
    return (names, col("base_demand_a"), B, col("unit_cost"), col("min_markup"),
            col("max_price"), col("capacity"), col("quad_term_c"))


(names, a, B, cost, min_markup, p_max, capacity, c) = load_data()
# base demand a (units at price 0), unit cost, price must be at least cost * (1 + min_markup)
p_min = cost * (1 + min_markup)

# Case 2 extra demand term: d_i += c_i * p_i^2. It makes the demand decline flatten at high
# prices (own-price slope -B_ii + 2 c_i p_i gets closer to zero). Chosen only to break convexity.

B_sym = (B + B.T) / 2

assert np.all(np.linalg.eigvalsh(B_sym) > 0), "B_sym must be positive definite"
assert np.all(B - np.diag(np.diag(B)) >= 0), "off-diagonal entries of B must be >= 0 (complements)"

# Case 3: tangent line of c p^2 at p0:  c p^2 ~ c (2 p0 p - p0^2)
#   d3(p) = a3 - B3 p   with a3 = a - c p0^2 and B3 = B - diag(2 c p0)
p0 = (p_min + p_max) / 2                    # reference price: middle of the price range

a3 = a - c * p0**2

B3 = B - np.diag(2 * c * p0)

B3_sym = (B3 + B3.T) / 2

# B3 = B - diag(2 c p0). Needs 2 c_i p0_i < B_ii at least (positive diagonal); the assert below checks full positive definiteness.
assert np.all(np.linalg.eigvalsh(B3_sym) > 0), "B3_sym must be positive definite: needs 2 c_i p0_i < B_ii (a smaller p0 or c keeps it true)"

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
