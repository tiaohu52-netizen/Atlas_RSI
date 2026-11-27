from fractions import Fraction as F
from itertools import product

import pytest

from atlas_runtime.continuation_event import evaluate
from atlas_runtime.continuation_locality import table_bound


def second_zero():
    return dict(initial="start",accepting=["yes"],transitions={
        "start":{"default":"last"}, "last":{"default":"no","rules":[{"tokens":[0],"to":"yes"}]},
        "yes":{"default":"yes"},"no":{"default":"no"}})


def as_bounds(row):
    return F(row["lower"]["fraction"]), F(row["upper"]["fraction"])


def test_identical_event_state_does_not_merge_different_model_histories():
    table={():([1,1],[1,1]),(0,):([1,0],[1,0]),(1,):([0,1],[1,0])}
    req=dict(horizon=2,node_budget=3,event=second_zero())
    partial=evaluate(table.__getitem__,dict(req,node_budget=2))
    assert as_bounds(partial["parent"]) == (F(1,2),1)
    assert as_bounds(partial["edited_minus_parent"]) == (-F(1,2),F(1,2))
    result=evaluate(table.__getitem__,req)
    assert [s["suffix"] for s in result["trace"]]==[[],[0],[1]]
    assert as_bounds(result["parent"])==(F(1,2),F(1,2))
    assert as_bounds(result["edited_minus_parent"])==(F(1,2),F(1,2))
    for arm in ("parent","edited"):
        assert result[arm]["unresolved_mass"]["fraction"]=="0"


def test_disjoint_reachable_prefixes_may_omit_only_the_zero_mass_arm():
    rows={():([1,0],[0,1]), (0,):([1,0],None), (1,):(None,[0,1])}
    req=dict(horizon=2,node_budget=3,event=second_zero())
    report=evaluate(rows.__getitem__, req)
    assert as_bounds(report["edited_minus_parent"])==(-1,-1)
    rows[(0,)]=(None,[1,0])
    with pytest.raises(ValueError,match="reachable"):
        evaluate(rows.__getitem__,req)


def test_zero_budget_uses_length_period_and_stops_consume_the_transition():
    event=dict(initial="even",accepting=["odd"],transitions={
        "even":{"default":"odd"},"odd":{"default":"even"}})
    def impossible(_):
        raise AssertionError("no forward is necessary")
    opts=dict(node_budget=0,alphabet_size=2,event=event)
    for h in (0,10**12,10**12+1):
        r=evaluate(impossible,dict(opts,horizon=h))
        assert as_bounds(r["parent"])==(h%2,h%2) and r["queried_prefixes"]==0
    r=evaluate(impossible,dict(horizon=10**12+1,node_budget=0,event=event))
    assert as_bounds(r["parent"])==(1,1) and r["alphabet_status"]=="unobserved"
    table={():([1,3],[3,1])}
    r=evaluate(table.__getitem__,dict(opts,node_budget=1,horizon=2,stop_ids=[1]))
    assert as_bounds(r["parent"])==(F(3,4),F(3,4)) and as_bounds(r["edited"])==(F(1,4),F(1,4))
    groups=r["determined_mass_by_reason"]
    assert groups["stop_accepted"]["parent"]["fraction"]=="3/4"
    assert groups["early_rejected"]["parent"]["fraction"]=="1/4"


def test_event_table_and_outward_endpoints_for_nonrepresentable_mass():
    event=dict(initial="s",accepting=["t"],transitions={
        "s":{"default":"s","rules":[dict(tokens=[0],to="t")]},"t":{"default":"t"}})
    values=[2**54+1,2**54-1]
    result=table_bound(dict(horizon=1,node_budget=1,event=event,
                            conditionals=[dict(suffix=[],parent=values,edited=[1,1])]))
    truth=F(values[0],sum(values))
    assert as_bounds(result["parent"])==(truth,truth)
    assert F(result["parent"]["lower"]["value"])<=truth<=F(result["parent"]["upper"]["value"])
    assert as_bounds(result["edited_minus_parent"])==(F(1,2)-truth,F(1,2)-truth)


@pytest.mark.parametrize("edges",([{"tokens":[0,0],"to":"s"}],[{"tokens":[3],"to":"s"}],
                                  [{"tokens":[0],"to":"missing"}],[]))
def test_rejects_non_deterministic_or_incomplete_alphabet(edges):
    with pytest.raises(ValueError):
        evaluate(lambda _: (_ for _ in ()).throw(AssertionError()),dict(horizon=1,node_budget=0,alphabet_size=3,
            event=dict(initial="s",accepting=["s"],transitions={"s":{"rules":edges}})))


def test_every_budget_encloses_a_full_independent_sum_with_early_stops():
    table={():([2,3,4],[4,2,3])}
    for depth in (1,2):
        for path in product(range(3),repeat=depth):
            a,b=1+sum(path),1+sum((i+1)*v for i,v in enumerate(path))
            table[path]=([0,a,2*b],[a,2,b])
    event=dict(initial="s",accepting=["t"],transitions={
        "s":{"default":"s","rules":[dict(tokens=[2],to="t")]},
        "t":{"default":"t","rules":[dict(tokens=[2],to="s")]}})
    for stops in ([],[0],[2],[0,1,2]):
        total=[F(0),F(0)]
        def visit(path,weight,arm):
            if len(path)==3 or (path and path[-1] in stops):
                total[arm]+=weight*(path.count(2)%2)
                return
            w=table[path][arm]
            for i,x in enumerate(w):
                visit(path+(i,),weight*F(x,sum(w)),arm)
        for arm in range(2):
            visit((),F(1),arm)
        for budget in range(14):
            r=evaluate(table.__getitem__,dict(event=event,horizon=3,node_budget=budget,alphabet_size=3,stop_ids=stops))
            for key,expected in zip(("parent","edited","edited_minus_parent"),[*total,total[1]-total[0]],strict=True):
                lo,hi=as_bounds(r[key])
                assert lo<=expected<=hi
                if budget==13:
                    assert lo==hi

