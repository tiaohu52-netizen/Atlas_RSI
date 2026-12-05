from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.live_state_controller import release_journal
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.resident_research import research
from atlas_runtime.weight_coordinates import WeightCoordinates


class Body(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=torch.nn.Embedding(7,4)
    def forward(self,input_ids,use_cache=False):
        return {"h":self.emb(input_ids).cumsum(1)}


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body=Body()
        self.head=torch.nn.Linear(4,7)
        self.head.weight=self.body.emb.weight
    def forward(self,input_ids,use_cache=False):
        return {"logits":self.head(self.body(input_ids)["h"])}


def model_and_request(tmp_path,monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    torch.manual_seed(13)
    m=Model().eval()
    parent=state_sha256(m,64)
    A=[dict(parameter="head.weight",start=4,stop=8,direction=[.25,-.125,.1,.03])]
    with WeightCoordinates(m,A,2,"cpu") as j:
        j.apply([1]); sig=digest(j.receipts())
    live=SimpleNamespace(model=m,loaded=SimpleNamespace(model=m,meta={}),device="cpu",session="s",
        revision=0,position=0,finished=False,weight_digest_kind="torch_state_sha256",weight_chain=parent,
        base_model_digest=parent,_fingerprint_chunk_bytes=64,tokens=[1,2],forward_calls=0,
        invalidate_predictions=lambda:None,_refresh_execution=lambda _:None)
    q=dict(method="state_controller",operation="bind",edit=dict(expected_base_digest=parent,
        expected_weight_chain=parent,expected_candidate_sha256=sig,axes=A,candidate_point=[1]),
        policy=dict(tree={"action":1.},amplitudes=[0,.25,.5,1.]),tile_elements=2,vocab_block=3,sequence_block=4,
        linear_readout=dict(head="head",backbone="body",hidden=["h"]))
    return live,q


def act(live,handle,op="decide"):
    return research(live,dict(method="state_controller",operation=op,controller=handle))["research"]


def test_live_switch_receipts_and_exception_recover_previous_amplitude(tmp_path,monkeypatch):
    import atlas_runtime.live_state_controller as lc
    live,q=model_and_request(tmp_path,monkeypatch)
    parent=live.base_model_digest
    handle=research(live,q)["research"]["controller"]
    ctl=live._state_controller
    assert state_sha256(live.model,64)==parent
    first=act(live,handle)
    assert first["committed"] and first["sensor_backbone_forwards"]==1 and live.revision==1
    assert not act(live,handle)["committed"] and live.revision==1
    active=state_sha256(live.model,64)
    def failure(*unused,**kwargs):raise RuntimeError("sensor failed")
    with monkeypatch.context() as patch:
        patch.setattr(lc,"parent_observation",failure)
        with pytest.raises(RuntimeError,match="sensor failed"):act(live,handle)
    assert state_sha256(live.model,64)==active
    with pytest.raises(ValueError,match="unknown"):act(live,"different-session-handle")
    released=act(live,handle,"release")
    assert released["committed"] and released["edits"][0]["before_digest"]==first["edits"][0]["after_digest"]
    assert released["edits"][0]["after_digest"]==first["edits"][0]["before_digest"]
    assert live.revision==2 and state_sha256(live.model,64)==parent
    assert ctl.journal.file.closed and live._state_controller is None


def test_stale_controller_drops_handles_without_writing_other_updates(tmp_path,monkeypatch):
    live,q=model_and_request(tmp_path,monkeypatch)
    handle=research(live,q)["research"]["controller"]
    ctl=live._state_controller
    act(live,handle)
    with torch.no_grad():live.model.head.weight[1].fill_(3.)
    live.revision+=1
    live.weight_chain="another-chain"
    other=state_sha256(live.model,64)
    with pytest.raises(ValueError,match="invalidated"):act(live,handle,"release")
    assert state_sha256(live.model,64)==other and ctl.journal.file.closed


def test_bind_failure_and_close_cleanup_restore_original_bytes(tmp_path,monkeypatch):
    live,q=model_and_request(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match="unit direction"):
        research(live,dict(q,edit=dict(q["edit"],expected_candidate_sha256="wrong")))
    assert not getattr(live,"_state_controller",None) and live.base_model_digest==state_sha256(live.model,64)
    handle=research(live,q)["research"]["controller"]
    ctl=live._state_controller
    act(live,handle)
    release_journal(live,restore=True)
    assert state_sha256(live.model,64)==live.base_model_digest and ctl.journal.file.closed


def test_observation_profile_must_match_transported_model(tmp_path,monkeypatch):
    from atlas_runtime.state_policy_execute import observation_options
    live,q=model_and_request(tmp_path,monkeypatch)
    edit=q["edit"]
    mapping=dict(target_parent=edit["expected_base_digest"],target_edit=edit["expected_candidate_sha256"],
                 target_observation_profile={"prefix_shape":"fixed_blocks","padding_id":0})
    with pytest.raises(ValueError,match="profiles differ"):
        observation_options(live.model,dict(q,feature_map=mapping),edit)
    choices=observation_options(live.model,dict(q,feature_map=mapping,prefix_shape="fixed_blocks"),edit)
    assert choices["feature_map"]==mapping
    with pytest.raises(ValueError,match="different target"):
        observation_options(live.model,dict(q,feature_map=dict(mapping,target_parent="wrong")),edit)
    with pytest.raises(ValueError,match="two consecutive"):
        observation_options(live.model,dict(q,projection_history=1),edit)


def test_fixed_observations_can_be_scored_on_both_ordinary_and_padded_prefixes(tmp_path,monkeypatch):
    from atlas_runtime.state_policy_execute import execute
    live,q=model_and_request(tmp_path,monkeypatch)
    req=dict(q,fingerprint_chunk_bytes=64,steps=[{"prefix":[1,4,2],"target":3}],capture_score_steps=[0],
             prefix_shape="fixed_blocks")
    fixed=execute(live.loaded,req,"cpu")
    dynamic=execute(live.loaded,dict(req,output_prefix_shape="document"),"cpu")
    a,b=fixed["results"][0],dynamic["results"][0]
    assert a["features"]==b["features"] and a["amplitude"]==b["amplitude"]
    assert a["logits"]==pytest.approx(b["logits"],abs=1e-6)
    assert len(a["logits"])==7 and state_sha256(live.model,64)==live.base_model_digest
    with pytest.raises(ValueError,match="indices"):
        execute(live.loaded,dict(req,capture_score_steps=[1]),"cpu")
