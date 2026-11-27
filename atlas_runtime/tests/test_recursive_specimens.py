import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas_runtime import adapters
from atlas_runtime.specimens.active import Surface
from atlas_runtime.specimens.envelope import EnvelopeModel, declaration, interval
from atlas_runtime.specimens.recursive import recursive_study


def test_grandchild_relay_returns_to_root_and_changes_the_model(tmp_path):
    events = []
    def observe(p):
        assert events[-1]["event"]=="forecast" and events[-1]["point"]==list(p)
        return p[0]**2, -p[0]**2
    points=[(i/16,) for i in range(17)]
    audit=[(.123,),(.934,)]
    r=recursive_study(observe,points,trials=13,depth=3,virtual_trials=8,seed=7,lipschitz=.05,
                      audit_points=audit,directory=tmp_path,record=events.append,axes=["amplitude"])
    assert r["parent_calls"]==13 and r["audit_parent_calls"]==2 and r["fit_parent_calls"]==11
    assert r["virtual_calls"]<=8*len(r["rounds"]) and r["root_repeat_error"]==0.
    assert r["slope_violations"] and r["fitted_lipschitz"] > r["declared_lipschitz"]
    assert any(row.get("interval_excess",0)>0 for row in r["rounds"])
    all_nodes = [n for row in r["rounds"] for n in row["virtual_nodes"]]
    assert max(n["level"] for n in all_nodes)==3
    assert sum(len(n["specimen"]["samples"]) for n in all_nodes)==r["virtual_calls"]
    for row in r["rounds"]:
        nodes=row["virtual_nodes"]
        if nodes:
            assert nodes[0]["candidate"]==row["point"]
        for n in nodes:
            assert json.loads(Path(n["specimen_path"]).read_bytes()) == n["specimen"]
            for relay in n["relayed_predictions"]:
                child=nodes[relay["child"]]
                assert child["parent"]==n["id"] and child["candidate"]==relay["point"]
                assert relay["parent_value"] == next(s["value"][0] for s in n["specimen"]["samples"]
                                                     if s["point"]==relay["point"])
    model=adapters.load(r["specimen_path"]).model
    assert isinstance(model,EnvelopeModel)
    for x,y in model.samples.items():
        assert x not in audit and model.forward(x)==y
    assert all(list(model.forward(row["point"]))==row["prediction"] for row in r["audit"])
    assert r["envelope_scope"].startswith("empirical")


def test_two_extremal_children_enclose_a_known_lipschitz_surface():
    points=[(i/4,j/4) for i in range(5) for j in range(5)]
    def read(x):
        return [max(x),min(x)]
    r=recursive_study(read,points,trials=9,lipschitz=1,depth=2,virtual_trials=4)
    fitted=EnvelopeModel(r["specimen"])
    assert r["envelope_scope"].startswith("conditional")
    for x in points:
        lo,hi=interval(fitted.samples,1,x)
        assert all(a<=y<=b for a,y,b in zip(lo,read(x),hi))
    for role in ("lower","upper"):
        competitor=EnvelopeModel(dict(r["specimen"],role=role))
        assert all(competitor.forward(x)==v for x,v in fitted.samples.items())


def test_prior_is_a_rival_not_an_observation():
    points=[(i/8,) for i in range(9)]
    previous=recursive_study(lambda p:p[0],points,trials=6,axes=["dose"])
    changed=recursive_study(lambda p:4-p[0],points,trials=6,axes=["dose"],prior=previous["specimen"])
    assert changed["prior_status"]=="prediction only" and changed["prior_sha256"]
    assert changed["prior_calls"]>=changed["parent_calls"]
    assert all(row["observed"]==[4-row["point"][0]] and row["prior_error"]>=2-1e-15 for row in changed["rounds"])
    widened=recursive_study(lambda p:2*p[0],[*points,(2.,)],trials=3,axes=["dose"],prior=previous["specimen"])
    assert widened["prior_calls"]==0 and widened["prior_status"]=="prior does not cover this coordinate box"


def test_repeat_and_revision_change_prevent_false_fit():
    calls=[]
    def drift(x):
        calls.append(x)
        return len(calls)
    r=recursive_study(drift,[(1.,),(2.,)],trials=3)
    assert r["status"]=="non_reproducible_root" and r["parent_calls"]==2 and "specimen" not in r
    version=[0]
    def write(x):
        version[0]+=1
        return x
    r=recursive_study(write,[(1.,),(2.,)],trials=3,revision=lambda:version[0])
    assert r["status"]=="revision_changed" and r["parent_calls"]==1 and "specimen" not in r


def test_no_audit_leakage_through_aliases_or_coordinates():
    with pytest.raises(ValueError,match="physically distinct"):
        recursive_study(lambda p:p,[(.11,),(.22,)],trials=3,
                        audit_points=[(.109,)],input_key=lambda p:round(p[0],1))
    with pytest.raises(ValueError,match="slope contradicts"):
        EnvelopeModel(declaration({(0.,):(0.,),(1.,):(3.,)},2.,["a"],[(0.,1.)],{}))
    r=recursive_study(lambda x:math.sin(x[0]),[(1.,),(2.,)],trials=0)
    assert r["parent_calls"]==r["virtual_calls"]==0 and "specimen" not in r


def test_small_real_repeat_change_is_visible_at_any_readout_scale():
    def read(options):
        samples = iter((0.0, 1e-12, 0.5))
        return recursive_study(lambda _: next(samples), [(0.,), (1.,)], trials=3, lipschitz=1., **options)

    exact = read({})
    assert exact["status"] == "non_reproducible_root" and exact["root_repeat_error"] == 1e-12
    permitted = read({"tolerance": 2e-12})
    assert permitted["status"] == "ready" and permitted["envelope_scope"].startswith("empirical")


def test_surface_extension_can_run_against_the_already_resident_parent(monkeypatch,tmp_path):
    import atlas_runtime.model_exploration as exploration
    from python.worker_op_explore_model import op_explore_model
    called=[]
    def observe(levels):
        called.append(levels.copy())
        return (levels.get("amount",0)**2,)
    surf=Surface(("amount",),lambda a:observe(dict.fromkeys(a,1)),{},forward_calls=lambda:len(called),
                 continuous=("amount",),observe_levels=observe)
    loaded=SimpleNamespace(model=SimpleNamespace(atlas_experiment_surface=lambda _:surf),manifest={},meta={})
    worker=SimpleNamespace(device="cpu",load=lambda _:loaded,resident=lambda:["resident"],
                           unload=lambda _:pytest.fail("must preserve an existing resident parent"))
    monkeypatch.setattr(exploration.adapters,"adapter_for",lambda _:SimpleNamespace(
        location="",status="resolved",adapter=SimpleNamespace(name="test")))
    req=dict(model="resident",id="rec",trials=9,specimen_dir=str(tmp_path),experiment=dict(
        recursion=dict(points=[[i/8] for i in range(9)],depth=3,virtual_trials=8,audit_points=[[.33]])))
    done=op_explore_model(worker,req)[0]["done"]
    result=done["output"]["value"]
    assert len(called)==done["n_forward"]==done["n_rows"]==result["recursive_study"]["parent_calls"]
    assert adapters.load(result["specimen_path"]).model.forward([.33]) == tuple(result["recursive_study"]["audit"][0]["prediction"])
