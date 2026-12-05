import numpy as np
import pytest
import torch

from atlas_runtime.state_control import actions,decide
from atlas_runtime.state_observations import FEATURES,collect
from atlas_runtime.state_policy_evaluation import Bank,score
from atlas_runtime.state_policy_fit import train_tree,prune


def test_state_features_are_causal_and_readout_matches_dense():
    torch.manual_seed(13)
    layer=torch.nn.Linear(11,47)
    h=torch.randn(15,11)
    ids=torch.randint(0,47,(15,)); ids2=torch.randint(0,47,(15,))
    rows=torch.tensor([5,15,37]);d=torch.randn(3,11)*.1
    with torch.no_grad():
        nll,x=collect(h,layer,ids,ids2,rows,d,seq_block=5,vocab_block=4,with_features=True)
        nll2,y=collect(h,layer,ids,None,rows,d,seq_block=7,vocab_block=9,with_features=True)
        assert nll2 is None
        original=layer(h).double()
        expected=torch.nn.functional.cross_entropy(original,ids2,reduction="none")
        np.testing.assert_allclose(expected.numpy(),nll,atol=1e-6)
        np.testing.assert_allclose(x,y,atol=1e-6)
        _,first=collect(h[:6],layer,ids[:6],torch.zeros(6,dtype=torch.long),rows,d,
                        seq_block=3,vocab_block=8,with_features=True)
        np.testing.assert_allclose(first,x[:6],atol=1e-6)
        obs={key:x[:,i] for i,key in enumerate(FEATURES)}
        edit=original.clone();edit[:,rows]+=h.double()@d.double().T
        p=torch.softmax(original,-1)
        kl=(p*(original.log_softmax(-1)-edit.log_softmax(-1))).sum(-1)
        np.testing.assert_allclose(kl.numpy(),obs["parameter.output_only_kl"],atol=2e-7)
        observed=-original.log_softmax(-1)[torch.arange(14),ids[1:]]/np.log(47)
        np.testing.assert_allclose(observed.numpy(),obs["trajectory.last_observed_surprisal"][1:],atol=1e-6)


def test_curve_learns_multiple_doses_and_exact_return_to_zero():
    x=np.tile(np.array([-.5,.0,.5]),32)[:,None]
    g=np.array([0.,.25,1.])
    optimum=np.tile(g,32)
    losses=2.+(optimum[:,None]-g[None,:])**2
    bank=Bank(x,losses,np.arange(0,len(x)+1,3),[str(i) for i in range(32)],["hidden.test"],g.tolist())
    tree=prune(train_tree(bank,bank.names,3,5,3,0.,"risk"),3)
    policy={"tree":tree,"amplitudes":list(g)}
    np.testing.assert_allclose(actions(policy,bank.names,x),optimum)
    assert decide(policy,{"hidden.test":-.6})==0.
    assert score(bank,optimum,1.96,4)["upper"]<0
    with pytest.raises(ValueError):
        actions(policy,bank.names,[[np.nan]])


def test_kernel_shape_depends_on_the_boundary_without_future_length_or_token_information():
    from atlas_runtime.state_observations import prefix_hidden
    def body(ids):
        return (ids.double().cumsum(1)+ids.shape[1]/100).unsqueeze(-1)
    seq=torch.tensor([[1,2,3,4,5,6,7]])
    observed,calls=prefix_hidden(body,seq,3,"fixed_blocks",8)
    assert calls==3 and observed.shape==(7,1)
    for current in range(1,8):
        replay,_=prefix_hidden(body,seq[:,:current],3,"fixed_blocks",8,fill_token=19)
        assert torch.equal(replay,observed[:current])
    ordinary,_=prefix_hidden(body,seq,3,"document")
    assert not torch.equal(ordinary,observed)


def test_sequential_physical_retraction_uses_only_already_revealed_evidence():
    from atlas_runtime.state_policy_sequential import EvidenceDose
    grid=[0.,.25,.5,1.]
    prior={"parent":.1,"reduced":.2,"state":.7}
    m=EvidenceDose(grid,prior)
    with pytest.raises(ValueError,match="before"):m.observe({0.:0.})
    d=m.decide(1.);assert d["dose"]==1.
    with pytest.raises(ValueError,match="previous"):m.decide(1.)
    for i in range(3):
        r=m.observe({0.:.1,.5:3.,1.:6.})
        assert r["state"]["mixed_nll"]<=r["mixture_nll_upper"]+1e-12
        d=m.decide(1.)
    assert d["dose"]==0. and d["prior_dose"]==1.
    assert EvidenceDose(grid,prior).decide(1.)["dose"]==1.


def test_fixed_block_audit_records_document_after_dense_controls_and_rolls_back(tmp_path,monkeypatch):
    import hashlib
    import json
    from types import SimpleNamespace
    from transformers import GPT2Config,GPT2LMHeadModel
    from atlas_runtime.cooperative_lineage import digest
    from atlas_runtime.model_identity import state_sha256
    from atlas_runtime.state_response_bank import measure
    from atlas_runtime.weight_coordinates import WeightCoordinates
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    model=GPT2LMHeadModel(GPT2Config(vocab_size=19,n_embd=12,n_head=3,n_layer=1,n_positions=24)).eval()
    loaded=SimpleNamespace(model=model,graph_execution=None)
    axes=[dict(parameter="lm_head.weight",start=12,stop=24,scale=.05)]
    parent=state_sha256(model,1024)
    with WeightCoordinates(model,axes,4) as journal:
        journal.apply([1.])
        expected=digest(journal.receipts())
    raw=json.dumps(dict(document="known",tokens=[1,7,2,8,3,6,5])).encode()+b"\n"
    panel=tmp_path/"docs.jsonl";panel.write_bytes(raw)
    req=dict(edit=dict(axes=axes,candidate_point=[1.],expected_base_digest=parent,expected_candidate_sha256=expected),
        documents=dict(path=str(panel),sha256=hashlib.sha256(raw).hexdigest()),amplitudes=[0.,.5,1.],
        sequence_block=4,vocab_block=5,tile_elements=4,fingerprint_chunk_bytes=1024,
        prefix_shape="fixed_blocks",control_sequences=[[4,7,2,3,5]],control_max_abs_nll_error=.0001,
        bank_path=str(tmp_path/"result.npz"))
    result=measure(loaded,req,"cpu")
    assert result["parent_restored"] and result["targets"]==6 and state_sha256(model,1024)==parent
    assert all(s["replaced_future_max_logit_error"]<1e-5 for s in result["controls"])
    with np.load(req["bank_path"]) as saved:
        assert saved["document_ids"].tolist()==["known"] and saved["offsets"].tolist()==[0,6]
