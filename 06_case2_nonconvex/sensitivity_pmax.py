"""Sensitivity of the case 2 optimum to the assumed maximum price. Run: python sensitivity_pmax.py | tee sensitivity_pmax_output.txt"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))          # this stage folder (case2_nonconvex)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "03_model"))

import model as dm  # noqa: E402
from case2_nonconvex import solve_case2_multistart  # noqa: E402
from model import demand_2  # noqa: E402

print("Case 2 (SLSQP multistart, 100 starts) for different maximum prices:")
for pm in [1.5, 1.8, 2.0, 2.2]:
    dm.p_max = np.full(3, pm)  # feasible() reads the module-level p_max
    found, n_fail = solve_case2_multistart(n_starts=100, pmax=pm)
    r, p = found[0]
    print(f"  p_max {pm}: prices {p.round(2)} revenue {r:.2f}  demand {demand_2(p).round(1)}  ({len(found)} runs ok, {n_fail} rejected)")
