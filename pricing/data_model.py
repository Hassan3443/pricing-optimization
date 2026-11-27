"""Data and model (member 1): synthetic data, demand and revenue functions, Hessians, feasibility.

ALL DATA IS SYNTHETIC. The numbers are made up for the exercise and do not come from a real shop.
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True)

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
