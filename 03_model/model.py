"""Loads product data, demand and revenue functions, Hessians, and feasibility checks.
Demand parameters are fitted from real UCI Online Retail data using fit_demand.py.
Other parameters are assumptions stored in data/products.csv"""

import csv
import os
import numpy as np

np.set_printoptions(precision=3, suppress=True)

# CASE1: 3 products with demand (d_i(p) = a_i - sum_j B_ij * p_j)
# Diagonal B_ii: own-price effects, positive off-diagonal B_ij
# represents weak complements: increasing one product's price reduces demand for another
# Each product has base demand, cost, markup, price limits, capacity, and a case 2 term

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(ROOT_DIR, "data", "products.csv")

def load_data(path=DATA_FILE):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
        
    names = [row["product"] for row in rows]
    base_demand = []
    unit_cost = []
    min_markup = []
    max_price = []
    capacity = []
    quad_term = []
    B = []

    for row in rows:
        base_demand.append(float(row["base_demand_a"]))
        unit_cost.append(float(row["unit_cost"]))
        min_markup.append(float(row["min_markup"]))
        max_price.append(float(row["max_price"]))
        capacity.append(float(row["capacity"]))
        quad_term.append(float(row["quad_term_c"]))

        B_row = [float(row[f"B_to_{name}"]) for name in names]
        B.append(B_row)

    return (
        names,
        np.array(base_demand),
        np.array(B),
        np.array(unit_cost),
        np.array(min_markup),
        np.array(max_price),
        np.array(capacity),
        np.array(quad_term),
    )


(names, a, B, cost, min_markup, p_max, capacity, c) = load_data()
p_min = cost * (1 + min_markup)

# CASE2: Adds extra demand term: d_i += c_i * p_i^2 to flatten demand decline at higher prices
# making the model non-concave

B_sym = (B + B.T) / 2

assert np.all(np.linalg.eigvalsh(B_sym) > 0), "B_sym must be positive definite"
assert np.all(B - np.diag(np.diag(B)) >= 0), "off-diagonal entries of B must be >= 0 (complements)"

# CASE3: Replaces the quadratic term with its tangent line at p0,
# resulting in a linear demand model with adjusted intercept and slopes.
p0 = (p_min + p_max) / 2                    
a3 = a - c * p0**2
B3 = B - np.diag(2 * c * p0)
B3_sym = (B3 + B3.T) / 2

assert np.all(np.linalg.eigvalsh(B3_sym) > 0), "B3_sym must be positive definite: needs 2 c_i p0_i < B_ii (a smaller p0 or c keeps it true)"

# --- Demand Functions ---
def demand_1(p):
    return a - B @ p

def demand_2(p):
    return a - B @ p + c * (p ** 2)

def demand_3(p):
    return a3 - B3 @ p

# --- Revenue Functions ---
def revenue_1(p):
    return p @ demand_1(p)

def revenue_2(p):
    return p @ demand_2(p)

def revenue_3(p):
    return p @ demand_3(p)

# --- Hessian Matrices (Second Derivatives) ---
def hessian_1():
    return -(B + B.T)

def hessian_2(p):
    return -(B + B.T) + np.diag(6 * c * p)

def hessian_3():
    return -(B3 + B3.T)

def feasible(p, demand_fn, tol=1e-6):
    d = demand_fn(p)
    if np.any(p < p_min - tol) or np.any(p > p_max + tol):
        return False
    if np.any(d > capacity + tol) or np.any(d < -tol):
        return False
    return True

def active_constraints(p, demand_fn, tol=1e-3):
    d = demand_fn(p)
    out = []

    for i in range(len(names)):
        if abs(d[i] - capacity[i]) < tol:
            out.append(f"capacity {names[i]}")
        if abs(d[i]) < tol:
            out.append(f"zero demand {names[i]}")
        if abs(p[i] - p_min[i]) < tol:
            out.append(f"min price {names[i]}")
        if abs(p[i] - p_max[i]) < tol:
            out.append(f"max price {names[i]}")

    if len(out) == 0:
        return ["none"]
    return out
