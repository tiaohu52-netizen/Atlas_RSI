from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.prefix_program import dense_effects,execute,matches
from atlas_runtime.prefix_selection import learn
from atlas_runtime.prefix_predicates import decisions
from atlas_runtime.tests.test_transfer_calibration import TiedReadout
from atlas_runtime.weight_coordinates import WeightCoordinates


def test_predicate_only_accepts_observable_prefix_data():
    p={"rules":[[{"kind":"prefix","tokens":[2,7]},{"kind":"length","value":3}],
                [{"kind":"suffix","tokens":[4,1]}]]}
    assert matches(p,[2,7,5]) and not matches(p,[2,7])
    assert matches(p,[8,4,1]) and not matches(p,[4,8,1])
    assert matches({"rules":[[{"kind":"exact","tokens":[1]}]]},[1])
    assert not matches({"rules":[]},[1])
    with pytest.raises(ValueError):matches({"rules":[[{"kind":"target","tokens":[1]}]]},[1])
    with pytest.raises(ValueError):matches(p,[True])
    incoming=iter([2,7,5,4,1,0])
    trace=decisions(p,incoming)
    assert not next(trace) and not next(trace) and next(trace)
    assert list(trace)==[False,True,False]


def test_reversible_gate_uses_only_selected_weights_and_drops_stale_scores(tmp_path,monkeypatch):
    from python.atlas_worker import Worker

    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    model=TiedReadout();loaded=SimpleNamespace(model=model);base=state_sha256(model,64)
    axes=[dict(parameter="norm.bias",start=1,stop=3,direction=[.25,-.5])]
    with WeightCoordinates(model,axes,2) as j:
        j.apply([1]);candidate=digest(j.receipts())
    edit=dict(expected_base_digest=base,expected_candidate_sha256=candidate,axes=axes,candidate_point=[1.])
    a=dict(prefix=[1],target=0,document="x",group="p");b=dict(prefix=[1,0],target=3,document="x",group="q")
    req=dict(edit=edit,tile_elements=2,fingerprint_chunk_bytes=128,position_block=1)
    source=dense_effects(loaded,dict(req,panels={"fit":[a,b]}),"cpu")["panels"]["fit"]["documents"]["x"]
    p=dict(rules=[[dict(kind="suffix",tokens=[1])]])
    run=execute(loaded,dict(req,policy=p,steps=[a,b,dict(a,target=2),b]),"cpu")
    assert [r["enabled"] for r in run["results"]]==[True,False,True,False]
    assert all(x["logit_sha256"]==y["logit_sha256"] for x,y in zip(run["results"][:2],run["results"][2:]))
    assert run["results"][0]["reference_nll"]==pytest.approx(source["parent_nll"][0]+source["delta"][0],abs=1e-6)
    assert run["results"][1]["reference_nll"]==pytest.approx(source["parent_nll"][1],abs=1e-6)
    assert state_sha256(model,64)==base and run["parent_restored"] and not list(tmp_path.iterdir())
    worker = Worker(SimpleNamespace(device="cpu"))
    worker.load = lambda _: loaded
    effects = worker.handle(dict(req, model="fixed-test-model", op="prefix_effects",
                                 panels={"fit": [a, b]}, output_contract="atlas.prefix_effects/1"))[-1]["done"]
    assert effects["output"]["schema"] == "atlas.prefix_effects/1"
    assert effects["output"]["value"]["panels"]["fit"]["documents"]["x"] == source
    assert effects["n_forward"] == 2
    typed = dict(req, model="fixed-test-model", steps=[a,b], op="prefix_program",
                 selection=dict(schema="atlas.prefix_selection/1", policy=p, policy_sha256=digest(p),
                                expected_base_digest=base, expected_candidate_sha256=candidate),
                 output_contract="atlas.prefix_program_result/1")
    measured = worker.handle(typed)[-1]["done"]
    assert measured["output"]["schema"] == "atlas.prefix_program_result/1"
    assert measured["output"]["value"]["results"] == run["results"][:2]
    assert state_sha256(model, 64) == base
    with pytest.raises(ValueError, match="candidate"):
        worker.handle(dict(typed, selection=dict(typed["selection"], expected_candidate_sha256="wrong")))
    with pytest.raises(ValueError,match="candidate"):
        execute(loaded,dict(req,policy=p,steps=[a,b],edit=dict(edit,expected_candidate_sha256="wrong")),"cpu")
    assert state_sha256(model,64)==base


def test_model_recovers_a_causal_suffix_on_independent_documents():
    import random
    rng=random.Random(117)
    panels={}
    for key,count in (("fit",50),("selection",24)):
        docs={}
        for i in range(count):
            seq=[rng.randrange(4) for _ in range(17)]
            docs[key+str(i)]={"tokens":seq,"parent_nll":[1.]*16,
                              "delta":[-.4 if t==2 else .2 for t in seq[:-1]]}
        panels[key]=dict(source={"rows":count},documents=docs)
    req=dict(effects=dict(expected_base_digest="base",expected_candidate_sha256="edit",panels=panels),
             challenge_documents=15,split_seed=8,pattern_tokens=2,max_clauses=3,minimum_documents=5,
             atoms_per_family=5,se_multiple=1.,folds=3,intersections=True,shortlist=10,
             recursion=dict(trials=15,depth=3,virtual_trials=5,seed=32))
    result=learn(req)
    assert result["selected"]["selection"]["upper"]<0
    for i in range(4):
        assert matches(result["policy"],[3,0,i])==(i==2)
    assert result["recursion"]["virtual_calls"]>0
    from python.atlas_worker import Worker

    worker = Worker(SimpleNamespace(device="cpu"))
    legacy = worker.handle(dict(req, op="prefix_selection"))[-1]["done"]["output"]
    assert legacy["schema"] == "application/json"
    req["effects"]["schema"] = "atlas.prefix_effects/1"
    typed = worker.handle(dict(req, op="prefix_selection", output_contract="atlas.prefix_selection/1"))[-1]["done"]["output"]
    assert typed["schema"] == "atlas.prefix_selection/1"
    assert typed["value"]["policy_sha256"] == legacy["value"]["policy_sha256"]
