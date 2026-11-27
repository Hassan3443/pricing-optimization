"""Sensitivity of the case 2 optimum to the assumed maximum price. Run: python sensitivity_pmax.py | tee sensitivity_pmax_output.txt"""
import numpy as np
from pricing.case2_nonconvex import solve_case2_multistart
import pricing.data_model as dm
from pricing.data_model import demand_2

print("Case 2 (SLSQP multistart, 100 starts) for different maximum prices:")
for pm in [1.5, 1.8, 2.0, 2.2]:
    dm.p_max = np.full(3, pm)  # feasible() reads the module-level p_max
    found, n_fail = solve_case2_multistart(n_starts=100, pmax=pm)
    r, p = found[0]
    print(f"  p_max {pm}: prices {p.round(2)} revenue {r:.2f}  demand {demand_2(p).round(1)}  ({len(found)} runs ok, {n_fail} rejected)")
