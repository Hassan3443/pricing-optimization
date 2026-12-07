import cvxpy as cp
from model import a, B, B_sym, p_min, p_max, capacity

def solve_case1():
    p = cp.Variable(3)
    
    demand_case1 = a - B @ p
    revenue_case1 = a @ p - cp.quad_form(p, B_sym)

    constraints = [
        p <= p_max, 
        p >= p_min, 
        demand_case1 <= capacity, 
        demand_case1 >= 0
        ]
    
    prob_case1 = cp.Problem(cp.Maximize(revenue_case1), constraints)
    print("Case 1 is DCP ?:", prob_case1.is_dcp())
    
    naive_revenue_case1 = cp.sum(cp.multiply(p, demand_case1))
    naive_prob = cp.Problem(cp.Maximize(naive_revenue_case1), constraints)
    print("Naive revenue form is DCP ?:", naive_prob.is_dcp())
    prob_case1.solve()
    return p.value, prob_case1.value, prob_case1.status
