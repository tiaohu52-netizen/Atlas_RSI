from copy import deepcopy
from fractions import Fraction
from itertools import product
import pytest

from atlas_runtime.linear_equivalence import LinearRepresentation, compare, number
from atlas_runtime.specimens.affine_switching import affine_representations, apply_affine, unobserved_affine_form
from examples.study_exact_equivalence import delayed_example


def test_undetected_at_every_short_probe_then_distinguishing_word():
    req=delayed_example()
    result=compare(req["left"],req["right"],probes=req["probes"])
    assert all(p["equal"] for p in result["probes"]) and len(result["probes"])==7
    witness=result["witness"]
    assert witness == dict(start="rest",word=["pulse"]*3,left={"signal":0},right={"signal":1},equal=False)
    assert compare(req["left"],req["right"],max_basis=0)["status"]=="undetermined"
    assert compare(req["left"],req["right"],probes=[witness],max_basis=0)["status"]=="different"


def test_exact_switches_match_independent_direct_affine_evaluation():
    maps={"base":{"p":["2/7",1,-2],"other":[5,.125,3]}, "child":{"p":[-1,.25,0],"other":[3,7,"-2/3"]},
          "third":{"p":[2,"-3/4",4],"other":[1,2,3]}}
    a,b = affine_representations(maps,"base")
    proof=compare(a,b)
    assert proof["status"]=="equivalent" and not proof["witness"]
    assert proof["applied_action_pairs"]==len(maps)*proof["reachable_rank"]
    for spec in (a,b):
        m=LinearRepresentation(spec)
        for length in range(4):
            for word in product(maps,repeat=length):
                arm=word[-1] if length else "base"
                for key,x in (("origin",[0,0]),("unit-0",[1,0]),("unit-1",[0,1])):
                    assert m.output(m.at(key,word)) == apply_affine(maps[arm],x)
    mutated=deepcopy(b)
    mutated["transitions"]["third"]=mutated["transitions"]["base"]
    result=compare(a,mutated)
    assert result["status"]=="different" and result["witness"]["word"]==["third"]


def test_dependent_unobservable_state_and_repeated_rational_actions():
    a=dict(initial={"x":[1,0]},transitions={"s":[["1/3",0],[0,4]]},readout={"v":[2,99]})
    b=dict(initial={"x":[2]},transitions={"s":[["1/3"]]},readout={"v":[1]})
    result=compare(a,b)
    assert result["status"]=="equivalent" and result["reachable_rank"]==1
    assert compare(a,b,max_basis=1)["status"]=="equivalent"
    b["transitions"]["s"]=[[1/3]]
    assert compare(a,b)["status"]=="different"


def test_finite_fit_only_identifies_an_affine_map_on_observed_affine_span():
    sampled=[[0,.125,1],[1,.375,3],[2,.625,5]]
    r=unobserved_affine_form(sampled)
    assert r["affine_rank"]==2
    w=list(map(number,r["coefficients"]))
    assert any(w) and all(sum(number(v)*b for v,b in zip(row+[1],w))==0 for row in sampled)
    assert unobserved_affine_form([[0,0],[1,0],[0,1]])["coefficients"] is None


def test_dimension_and_domain_errors_are_not_equalities():
    req=delayed_example()
    with pytest.raises(ValueError,match="align"):
        compare(req["left"],dict(req["right"],transitions={"go":[[1,0,0,0]]*4}))
    wrong=deepcopy(req["right"])
    wrong["transitions"]["reset"]={"entries":[[0,0,1],[0,0,1]]}
    with pytest.raises(ValueError,match="sparse"):
        compare(req["left"],wrong)
