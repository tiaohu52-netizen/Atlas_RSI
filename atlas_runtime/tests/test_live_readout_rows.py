import copy

import pytest
import torch

from atlas_runtime.tests.test_worker_live import PrefixModel,at,station


def test_live_terminal_rows_reuse_already_peeked_kv_and_match_independent_full_head(monkeypatch):
    model=PrefixModel()
    reference=copy.deepcopy(model)
    call,_=station(model,monkeypatch)
    state=call("open",model="finite",input_ids=[0,1],fingerprint_chunk_bytes=64,use_cache=True)
    base=state["base_model_digest"]
    state=call("step",reference_token=0,**at(state))
    before=call("peek",include_logits=True,distribution_reference="capture",**at(state))
    assert before["forward"]=="decode"
    state=call("research",study=dict(method="readout_rows",operation="bind",head="readout",rows=[1],delta=[[1.,0.]]),
               **at(before))
    assert state["research"]["feature_source"]=="verified_prefix_replay"
    assert state["research"]["supplemental_replay_forwards"]==2
    handle=state["research"]["handle"]
    def change(op,**args):
        return call("research",study=dict(method="readout_rows",operation=op,handle=handle,**args),**at(state))
    for level in (1.,-.5,0.,.25):
        state=change("set",amplitude=level)
        stale=handle
        handle=state["research"]["handle"]
        assert state["research"]["root_forward_calls"]==0 and state["weight_chain"]==base
        if level==1:
            assert state["revision"]==before["revision"]
            assert state["readout_revision"]==before["readout_revision"]+2
            with pytest.raises(ValueError,match="unknown terminal"):
                call("research",study=dict(method="readout_rows",operation="release",handle=stale),**at(state))
            with pytest.raises(ValueError,match="expected_readout_revision"):
                call("step",expected_readout_revision=before["readout_revision"],**at(state))
            with pytest.raises(ValueError,match="finite"):
                change("set",amplitude=float("nan"))
            with pytest.raises(ValueError,match="unknown terminal"):
                call("research",study=dict(method="readout_rows",operation="release",handle="other"),**at(state))
        observed=call("peek",include_logits=True,distribution_reference="compare",**at(state))
        assert observed["distribution"]["reference_readout_revision"]==before["readout_revision"]
        assert observed["prediction_reused"] and observed["tokens"]==before["tokens"]
        with torch.no_grad():
            reference.readout.weight.copy_(model.readout.weight)
            reference.readout.weight[1,0]+=level
            expected=reference(torch.tensor([before["tokens"]])).logits[0,-1].tolist()
        assert observed["logits"]==expected
        assert (observed["distribution"]["kl_reference_to_current_nats"]>0)==(level!=0)
    state=call("step",reference_token=2,expected_readout_revision=state["readout_revision"],**at(state))
    assert state["prediction_reused"] and state["tokens"]==before["tokens"]+[2]
    state=call("peek",include_logits=True,**at(state))
    assert state["forward"]=="decode"
    state=change("release",verify_model_state=True)
    assert state["research"]["model_state_sha256"]==base and "readout_rows" not in state
    assert call("peek",include_logits=True,**at(state))["prediction_reused"]
    assert model.readout.weight[1,0].item()==0


@pytest.mark.parametrize("inplace",[False,True])
def test_reject_postprocessed_scores_even_if_inplace_preserves_parent_values(monkeypatch,inplace):
    class ChangedOutput(PrefixModel):
        def forward(self,input_ids,past_key_values=None,use_cache=False):
            out=super().forward(input_ids,past_key_values=past_key_values,use_cache=use_cache)
            out.logits=out.logits.add_(0.) if inplace else out.logits.clone()
            return out
    call,_=station(ChangedOutput(),monkeypatch)
    state=call("open",model="not-affine-output",input_ids=[1,0],use_cache=True)
    raw=call("peek",include_logits=True,**at(state))
    with pytest.raises(ValueError,match="verified returned"):
        call("research",study=dict(method="readout_rows",operation="bind",head="readout",rows=[0],delta=[[0.,1.]]),
             **at(raw))
    after=call("peek",include_logits=True,**at(raw))
    assert after["prediction_reused"] and after["logits"]==raw["logits"] and after["revision"]==raw["revision"]


def test_ordinary_unbound_peek_has_no_readout_taps_and_binding_before_peek_uses_real_forward(monkeypatch):
    import atlas_runtime.live_readout_rows as module
    model=PrefixModel()
    call,_=station(model,monkeypatch)
    state=call("open",model="model",input_ids=[1],use_cache=True)
    with monkeypatch.context() as m:
        def forbidden(*args):raise AssertionError("unrequested sparse readout observation")
        m.setattr(module,"capture",forbidden)
        state=call("peek",include_logits=True,**at(state))
        state=call("step",reference_token=2,**at(state))
    state=call("research",study=dict(method="readout_rows",operation="bind",head="readout",rows=[0],delta=[[0.,1.]]),
               **at(state))
    assert state["research"]["feature_source"]=="current_forward"
    assert state["research"]["root_forward_calls"]==1 and state["research"]["supplemental_replay_forwards"]==0
    assert state["readout_rows"]["storage"]["pending_feature_bytes"]==8
    old_handle=state["research"]["handle"]
    edited=call("edit",edits=[dict(parameter="emb.weight",op="zero")],metric_inline_limit=1,**at(state))
    assert edited["invalidated_readout_rows"]==old_handle and "readout_rows" not in edited
