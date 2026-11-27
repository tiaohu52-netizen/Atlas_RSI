from types import SimpleNamespace
import copy

import numpy as np
import pytest

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.kv_edit_transfer import _contrast, _run
from atlas_runtime.kv_reuse_equivalence import certify
from atlas_runtime.tests.test_worker_live import PrefixModel
from atlas_runtime.weight_coordinates import WeightCoordinates


def test_finite_state_proof_separates_scores_distributions_and_latent_equality():
    base={"transition":{"0":{"x":"0"},"1":{"x":"1"}}, "readout":{"0":[0,1],"1":[2,3]}}
    adapted=copy.deepcopy(base)
    adapted["transition"]["0"]["x"]="1"
    req=dict(initial_state="0",tokens=["x"],variants={"a":base,"b":adapted})
    failure=certify(req)
    assert failure["status"]=="counterexample" and len(failure["trace"])==2
    exact=certify(dict(req,comparison="softmax_distribution"))
    assert exact["status"]=="equivalent" and exact["first_different_cache"]
    limited=certify(dict(req,comparison="softmax_distribution",max_product_states=1))
    assert limited["status"]=="undetermined" and not limited["exhausted"]


def test_switch_with_distinct_initial_states_can_preserve_first_token_only():
    model={"transition":{"u":{"x":"u"},"v":{"x":"v"}}, "readout":{"u":[0],"v":[1]}}
    variants={s:dict(model,initial_state=s) for s in ("u","v")}
    report=certify(dict(tokens=["x"], variants=variants))
    assert report["status"]=="counterexample" and len(report["trace"])==2


@pytest.mark.parametrize("parameter,cache_changed",[("readout.weight",False),("emb.weight",True)])
def test_physical_cache_and_paired_effect(parameter,cache_changed):
    model=PrefixModel()
    data=SimpleNamespace(model=model,manifest={})
    tokens=[0,1,0,2,0,1]
    schedule=[0.,1.,1.,0.,0.]
    edit={"candidate_point":[1.]}
    req=dict(edit=edit,model="additive-cache",vocab_block=3)
    scores={}
    traces={}
    with WeightCoordinates(model,[dict(parameter=parameter,start=0,stop=1)],64,"cpu") as journal:
        stamps={}
        for level in (0.,1.):
            journal.apply([level])
            stamps[level]=digest(journal.receipts())
        journal.apply([0.])
        for arm in ("parent","parent_reset","edit_reset","edit_reuse"):
            scores[arm],traces[arm]=_run(data,req,"cpu",journal,tokens,schedule,arm,set(range(5)),stamps)
        assert not any(r["changed"] for r in journal.receipts())
    assert traces["parent"]["modes"]["decode"]==4
    assert traces["edit_reset"]["modes"]["prefill"]==3
    assert (traces["parent_reset"]["samples"]["1"]["cache"]!=traces["edit_reset"]["samples"]["1"]["cache"])==cache_changed
    diffs,residual=_contrast(scores,np.zeros(len(schedule)))
    assert abs(diffs["reset_only"])<1e-14 and residual<1e-14
    if cache_changed:
        assert np.max(np.abs(scores["edit_reset"]-scores["edit_reuse"]))>1e-3
    else:
        assert np.array_equal(scores["edit_reset"],scores["edit_reuse"])


def test_worker_binds_frozen_data_and_streams_actual_document(tmp_path):
    import json
    from atlas_runtime.state_response_bank import checksum,save_bank
    from atlas_runtime.model_identity import state_sha256
    from python.worker_op_kv_edit_transfer import op_kv_edit_transfer

    model=PrefixModel()
    loaded=SimpleNamespace(model=model,manifest={})
    worker=SimpleNamespace(load=lambda _:loaded,device="cpu")
    axes=[dict(parameter="readout.weight",start=0,stop=1)]
    panel=tmp_path/"tokens.jsonl"
    panel.write_text(json.dumps(dict(document="doc",tokens=[0,1,2,0]))+"\n",encoding="utf8")
    parent=state_sha256(model,128)
    with WeightCoordinates(model,axes,64,"cpu") as journal:
        journal.apply([1.])
        unit=digest(journal.receipts())
    bank=save_bank(tmp_path/"state.npz",features=np.array([[0.],[1.],[1.]]),losses=np.zeros((3,2)),
                   feature_names=["h"],amplitudes=[0.,1.],offsets=[0,3],document_ids=["doc"],
                   parent_sha256=parent,edit_sha256=unit,panel_sha256=checksum(panel))
    req=dict(model="model",bank=bank,documents=dict(path=str(panel),sha256=checksum(panel)),
             edit=dict(expected_base_digest=parent,expected_candidate_sha256=unit,
                       expected_weight_chain=parent,axes=axes,candidate_point=[1.]),
             policy=dict(amplitudes=[0.,1.],tree=dict(feature="h",threshold=.5,
                                                       low=dict(action=0.),high=dict(action=1.))),
             selected_documents=["doc"],fingerprint_chunk_bytes=128,tile_elements=64,vocab_block=2,
             cache_sample_fractions=[0.,1.])
    events=[]
    result=op_kv_edit_transfer(worker,req,events.append)[0]["done"]
    assert result["n_forward"]==12 and result["output"]["value"]["parent_restored"]
    assert events[0]["observe"]["meta"]==dict(document="doc",targets=3)
    assert state_sha256(model,128)==parent
    with pytest.raises(ValueError,match="different parent_sha256"):
        op_kv_edit_transfer(worker,dict(req,edit=dict(req["edit"],expected_base_digest="other")))
