import math

import pytest
import torch

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.tests.test_worker_live import PrefixModel, at, station
from atlas_runtime.transfer_mechanism import _subdivide, cross_decomposition, prediction_transfer, witnesses
from atlas_runtime.weight_coordinates import WeightCoordinates


def test_crossed_panels_separate_marginal_and_pairing_changes():
    # Same context and label populations. Only the coupling changes, from diagonal to anti-diagonal.
    groups={"first":[{"target":0},{"target":1}],"second":[{"target":1},{"target":0}]}
    matrix=[[3.,-1.],[-1.,3.]]
    obs={}
    for key,rows in groups.items():
        obs[key]=[dict(document=f"{key}-{i}",target=r["target"],loss=matrix[i][r["target"]],
                       centered_target_gain=.2-matrix[i][r["target"]],kl=.2,losses=dict(enumerate(matrix[i])))
                  for i,r in enumerate(rows)]
    out=cross_decomposition(obs,groups,list(groups))
    assert out["target"]==out["context"]==out["closure_error"]==0.
    assert out["pairing"]==out["gap"]==-4.
    h=witnesses(obs,1.)
    assert all(v["excluded"] for v in h.values())
    assert h["context_plus_target"]["uniform_error_lower_bound"]==2.


def test_additive_field_has_no_rectangle_witness():
    obs={"a":[dict(document=str(i),losses={t:2*i-3*t for t in range(3)}) for i in range(4)]}
    h=witnesses(obs,0.)
    assert h["target_only"]["excluded"] and h["context_only"]["excluded"]
    assert not h["context_plus_target"]["excluded"]


def test_forecast_uses_development_even_when_audit_labels_unseen_in_natural_pairs():
    groups={"dev":[dict(target=0,weight=2.),dict(target=1,weight=1.)],"audit":[dict(target=2)]}
    readings={"dev":[dict(target=0,loss=-2.,losses={0:-2.,1:-1.,2:1.}),
                      dict(target=1,loss=1.,losses={0:0.,1:1.,2:4.})],
              "audit":[dict(target=2,loss=1.8,losses={0:0.,1:1.,2:1.8})]}
    result=prediction_transfer(readings,groups,["dev","audit"])
    assert result["naturally_seen_targets"]==0
    methods=result["predictions"]
    assert methods["crossed_token_mean"]["mean_absolute_error"]==pytest.approx(.2)
    assert methods["observed_token_mean"]["correct"]==0 and methods["crossed_token_mean"]["correct"]==1
    axes,_=_subdivide([dict(parameter="p",start=3,stop=6,direction=[1.,2.,3.])],[.5],[[1,2]])
    assert [a["direction"] for a in axes]==[[1.],[2.,3.]]


def test_worker_recursion_frozen_handoff_and_independent_exchange(tmp_path,monkeypatch):
    model=PrefixModel()
    request,_=station(model,monkeypatch)
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    s=request("open",model="fixture",input_ids=[0,1],fingerprint_chunk_bytes=48)
    axis=dict(parameter="readout.weight",start=0,stop=2,scale=.25)
    original=state_sha256(model,48)
    with WeightCoordinates(model,[axis],1) as journal:
        journal.apply([1]); sig=digest(journal.receipts())
    base=dict(method="transfer_mechanism",axes=[axis],point=[1],candidate_edits_sha256=sig,parent_sha256=original,
              source_prior={"group":1.},tile_elements=1,vocab_chunk=2)
    dev=[dict(document="d0",target=0,prefix=[0]),dict(document="d1",target=1,prefix=[1])]
    aud=[dict(document="a0",target=0,prefix=[0,1]),dict(document="a1",target=1,prefix=[1,1])]
    try_design=dict(base,phase="design",development={"group":dev},block_widths=[[1,1]],
                    recursion=dict(trials=6,depth=2,virtual_trials=4,seed=7),
                    points=[[0,0],[-1,1],[1,-1],[1,1],[-1,-1],[0,1],[1,0]])
    def study(data):
        return request("research",**at(s),study=data)["research"]
    result=study(try_design)
    h=result["handoff"]
    assert not result["committed"] and state_sha256(model,48)==original
    assert h["selected_point"]!=[0,0] and result["recursion"]["virtual_calls"]>0
    check=dict(base,phase="exchange",panels={"d":{"group":dev},"a":{"group":aud}},panel_order=["d","a"],
               hypothesis_tolerance_nats=0.,handoff=h,handoff_digest=digest(h))
    out=study(check)
    assert out["measured_forward_calls"]==16 and state_sha256(model,48)==original
    for arm in out["arms"].values():
        report=arm["sources"]["group"]
        assert abs(report["closure_error"])<1e-12 and report["max_log_loss_identity_error"]<1e-12
    matched=study(dict(check,norm_control=dict(for_arm="selected",relative_tolerance=1e-5,maximum_scale=2.,iterations=32)))
    assert matched["norm_control"]["matched_norm"]==pytest.approx(matched["norm_control"]["target_norm"],rel=1e-5)
    assert matched["arms"]["norm_matched_original"]["displacement_norm"]==matched["norm_control"]["matched_norm"]
    with pytest.raises(ValueError,match="physical|handoff"):
        study(dict(check,handoff=dict(h,selected_point=[0,0])))
    with pytest.raises(ValueError,match="overlap"):
        study(dict(check,panels={"a":{"group":dev},"d":{"group":dev}}))
    assert state_sha256(model,48)==original
