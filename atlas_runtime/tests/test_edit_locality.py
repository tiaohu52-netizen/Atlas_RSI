"""Independent LP, complete path enumeration, and admissible worst-case witnesses."""
from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest
from scipy.optimize import linprog

from atlas_runtime.continuation_locality import _lattice, bound, table_bound
from atlas_runtime.continuation_tail import estimate
from atlas_runtime.target_shift_radius import cost_curve, measure


def test_radius_matches_independent_minimum_l1_linear_program():
    rng=np.random.default_rng(9371)
    for _ in range(45):
        weights=rng.integers(0,8,size=6).tolist()
        weights[0]+=1
        p=np.array(weights)/sum(weights)
        c=rng.integers(-11,15,size=6).tolist()
        target=(max(c)+float(p@c))/2
        actual=cost_curve(c,dict(enumerate(weights)),["1/3"],target)
        result=linprog([0]*6+[.5]*6,
                      A_ub=np.r_[np.c_[np.eye(6),-np.eye(6)],np.c_[-np.eye(6),-np.eye(6)],[-np.r_[c,np.zeros(6)]]],
                      b_ub=np.r_[p,-p,-target],A_eq=[np.r_[np.ones(6),np.zeros(6)]],b_eq=[1])
        assert result.success
        assert actual["first_at_or_above"]["tv"]["value"]==pytest.approx(result.fun,abs=1e-10)


def test_outside_support_and_constant_loss_and_logit_gauge():
    result=cost_curve([-1,-1,3],{0:1,1:3},["1","1/4"])
    assert result["first_at_or_above"]["tv"]["fraction"]=="1/4"
    assert result["balls"][0]["mean"]["fraction"]=="3"
    assert cost_curve([-2,-2],{0:1},[1])["first_at_or_above"] is None
    assert cost_curve([0,0],{1:4},[])["first_at_or_above"]["tv"]["fraction"]=="0"
    r=dict(parent_logits=[1.5,-4,1],edited_logits=[0,-1,2],reference_weights={"1":3},radii=[1])
    shifted=dict(r,parent_logits=[x+45 for x in r["parent_logits"]],edited_logits=[x-12 for x in r["edited_logits"]])
    assert measure(r)==measure(shifted)
    with pytest.raises(ValueError):measure(dict(r,edited_logits=[2]))
    with pytest.raises(ValueError):cost_curve([4],{"01":1},[])
    with pytest.raises(ValueError):cost_curve([0],{0:1},["1.001"])
    huge=cost_curve([-(10**5000),10**5000],{0:1},[])
    assert huge["maximum_cost"]["value"] is None
    assert huge["first_at_or_above"]["tv"]["fraction"]=="1/2"


def exact_table(tv_table, horizon, stop):
    def walk(path,p,q):
        if len(path)==horizon or (path and path[-1] in stop):
            return abs(p-q)/2
        a,b=tv_table[path]
        return sum(walk(path+(i,),p*F(x,sum(a)),q*F(y,sum(b))) for i,(x,y) in enumerate(zip(a,b)))
    return walk((),F(1),F(1))


@pytest.mark.parametrize("stop",[[],[0]])
def test_bounds_enclose_all_paths_at_every_query_including_lattice_error(stop):
    rng=np.random.default_rng(939)
    for _ in range(6):
        table={path: [rng.integers(0,20,size=3).tolist() for j in range(2)]
               for length in range(3) for path in product(range(3),repeat=length)}
        truth=exact_table(table,3,stop)
        result=bound(table.__getitem__,horizon=3,node_budget=13,probability_bits=3,stop_ids=stop)
        fine=bound(table.__getitem__,horizon=3,node_budget=13,probability_bits=40,stop_ids=stop)
        lo,hi=0,1
        for trace in result["trace"]:
            a,b=(F(trace[k]["fraction"]) for k in ["lower","upper"])
            assert lo<=a<=truth<=b<=hi
            lo,hi=a,b
        assert F(fine["upper"]["fraction"])-F(fine["lower"]["fraction"]) < F(1,10**8)
        assert F(fine["lower"]["fraction"])<=truth<=F(fine["upper"]["fraction"])


def test_empty_or_unknown_conditionals_and_stopping_at_first_symbol():
    root={"suffix":[],"parent":[1,3],"edited":[3,1]}
    req=dict(conditionals=[root],horizon=8,node_budget=9,probability_bits=4,stop_ids=[0,1])
    r=table_bound(req)
    assert r["lower"]==r["upper"] and r["lower"]["fraction"]=="1/2"
    assert r["queried_prefixes"]==1
    with pytest.raises(ValueError,match="missing paired"):table_bound(dict(req,stop_ids=[]))
    with pytest.raises(ValueError):_lattice([0,0],4)
    with pytest.raises(ValueError):table_bound(dict(req,conditionals=[root,root]))
    unexamined=table_bound(dict(req,conditionals=[],node_budget=0))
    assert unexamined["queried_prefixes"]==0 and unexamined["upper"]["value"]==1
    empty=table_bound(dict(req,conditionals=[],horizon=0))
    assert empty["queried_prefixes"]==0 and empty["upper"]["value"]==0


def test_refining_node_with_most_shared_mass_uses_joint_prefix_probabilities():
    tables={():([4,1],[3,2]),(0,):([1,1],[0,1]),(1,):([0,1],[1,0])}
    r=bound(tables.__getitem__,horizon=2,node_budget=2,probability_bits=16)
    assert r["trace"][1]["suffix"]==[0]
    exact=exact_table(tables,2,[])
    assert F(r["lower"]["fraction"])<=exact<=F(r["upper"]["fraction"])


def test_tail_draw_law_matches_exhaustive_two_step_value_and_tickets_replay():
    table={():([2,1,1],[1,1,2]), (0,):([3,1,0],[1,1,2]),
           (1,):([1,3,0],[1,0,3]), (2,):([0,4,0],[2,1,1])}
    truth=exact_table(table,2,[])
    args=dict(probability_bits=4,stop_ids=[],top_count=1,samples=300,alpha="1/20")
    random_run=estimate(table.__getitem__,seed=109,**args)
    replay=estimate(table.__getitem__,tickets=random_run["tickets"],**args)
    assert replay["point_estimate"]==random_run["point_estimate"]
    assert replay["all_positive_overlap_branches_read"]
    assert replay["confidence_interval"]==replay["deterministic_interval"]
    assert replay["interval_under_iid_design"]==random_run["interval_under_iid_design"]
    for field in ["interval_under_iid_design","deterministic_interval"]:
        lo,hi=[F(v["fraction"]) for v in replay[field]]
        assert lo<=truth<=hi
    # Integrate the one-draw law by sending every possible ticket equally often.
    modulus=random_run["ticket_modulus"]
    runs=[estimate(table.__getitem__,tickets=[t]*2,**dict(args,samples=2)) for t in range(modulus)]
    mean=sum(F(r["point_estimate"]) for r in runs)/modulus
    assert mean==truth


def test_tail_rounding_stops_and_empty_unresolved_set():
    table={():([1,2,3],[4,1,5]),(1,):([2,1,1],[3,11,2]),(2,):([2,3,4],[1,2,1])}
    truth=exact_table(table,2,[0])
    result=estimate(table.__getitem__,probability_bits=35,stop_ids=[0],top_count=4,samples=50,alpha="1/20")
    assert result["samples"]==0 and result["distinct_tail_indices"]==0
    lo,hi=[F(v["fraction"]) for v in result["deterministic_interval"]]
    assert lo<=truth<=hi and hi-lo<F(1,10**8)
    with pytest.raises(ValueError,match="tickets"):
        estimate(table.__getitem__,probability_bits=4,stop_ids=[0],top_count=0,samples=2,alpha="1/20",tickets=[-1,0])
