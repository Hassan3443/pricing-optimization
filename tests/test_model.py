"""Plain asserts. Run from the repo root: python tests/test_model.py"""
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "03_model"))
from model import B, B3, c, hessian_1, hessian_2, hessian_3, p0, p_max, p_min, revenue_2, revenue_3

assert np.all(np.linalg.eigvalsh(hessian_1()) < 0), "case 1 Hessian must be negative definite"
assert np.all(np.linalg.eigvalsh(hessian_3()) < 0), "case 3 Hessian must be negative definite"
assert np.any(np.linalg.eigvalsh(hessian_2(p_max)) > 0), "case 2 Hessian must have a positive eigenvalue at p_max"
assert np.all(2 * c * p0 < np.diag(B)), "2 c_i p0_i < B_ii"
rng = np.random.default_rng(0)
for _ in range(1000):
    p = rng.uniform(p_min, p_max)
    assert abs((revenue_2(p) - revenue_3(p)) - np.sum(c * p * (p - p0) ** 2)) < 1e-9, "R2 - R3 identity"
print("all tests passed")
