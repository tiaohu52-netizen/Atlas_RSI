import hashlib

import numpy as np
import pytest

from atlas_runtime.material_reversal import decompose,forecast,profile


def _prof(groups):
    docs={}
    keys=set()
    for i,rows in enumerate(groups):
        leaves={}
        for cell,category,value in rows:
            keys.add(cell)
            counts=leaves.setdefault(cell,dict(count=[0,0],sum_effect=[0.,0.]))
            counts["count"][category]+=1
            counts["sum_effect"][category]+=value
        docs[str(i)]=dict(targets=len(rows),leaves=leaves)
    return dict(documents=docs,policy_ids=["first","second"],leaf_actions={k:[1.,0.] for k in keys},
                measured_outcomes=True,external_target_categories=True)


def test_equal_document_symmetric_shift_with_exclusive_states_and_nested_classes():
    aa=[[("common",0,2.),("common",0,1.),("one",1,6.)],[("common",1,.9)]]
    bb=[[("common",1,2.),("common",1,1.),("other",1,-6.)],[("common",1,.1)]]
    a,b=_prof(aa),_prof(bb)
    req=dict(bootstrap=dict(draws=64,level=.95,seed=6),minimum_documents=2,paired_documents=True)
    record=decompose(dict(req,profiles=[a,b]))
    reverse=decompose(dict(req,profiles=[b,a]))
    assert record["exclusive_mass"]==pytest.approx([1/6,1/6])
    assert record["leaves"]["one"]["sides"][1]["conditional_effect"] is None
    assert record["mean_before"]==pytest.approx((3.+.9)/2)
    assert record["mean_after"]==pytest.approx((-1.+.1)/2)
    assert record["parts"]["exclusive_leaf"]["value"]==pytest.approx(-2.)
    for k,v in record["parts"].items():
        assert v["value"]==pytest.approx(-reverse["parts"][k]["value"])
    assert record["maximum_algebraic_error"]<1e-14
    with pytest.raises(ValueError,match="pairing"):
        decompose(dict(req,profiles=[a,b],paired_documents=False))


def _request(path,malformed=False):
    policies=[dict(amplitudes=[0.,1.],tree={"action":a}) for a in (1.,0.)]
    np.savez(path,features=np.array([[.1,0.],[.2,.3],[.4,15.],[.1,.9]]),offsets=[0,2,4],
             feature_names=["parameter.output_only_kl","trajectory.last_observed_direction_advantage"],
             document_ids=["11","22"],parent_sha256="p",edit_sha256="e",panel_sha256="d",amplitudes=[0.,1.],
             losses=np.array([object()],dtype=object) if malformed else np.array([[4,4.1],[3,3.2],[1,.1],[1,.7]]))
    ref=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),parent_sha256="p",edit_sha256="e",panel_sha256="d")
    return dict(bank=ref,documents=["11","22"],contrast=policies)


def test_readout_lookahead_stays_in_document_and_counts_last_targets(tmp_path):
    req=_request(tmp_path/"measured.npz")
    out=profile(dict(req,unit_readout_terms=True),outcomes=True)
    assert out["documents"]["11"]["readout"]["negative_centered_target_shift"]==pytest.approx(-.15)
    assert out["documents"]["22"]["readout"]["negative_centered_target_shift"]==pytest.approx(-.45)
    for doc in out["documents"].values():
        assert doc["readout"]["unit_targets"]==1 and doc["readout"]["unobservable_final_targets"]==1


def test_new_predictions_work_without_readable_losses_or_external_labels(tmp_path):
    req=_request(tmp_path/"prior.npz")
    source=profile(req,outcomes=True)
    source["documents"]={"old"+k:v for k,v in source["documents"].items()}
    new=_request(tmp_path/"sealed.npz",True)
    out=forecast(dict(new,references={"ref":source},minimum_documents=2))
    assert out["loss_arrays_loaded"]==out["external_target_files_loaded"]==0
    assert out["forecasts"]["ref"]["marginal"]["conditional"]==pytest.approx((.15-.6)/2)
    with pytest.raises(ValueError,match="Object arrays"):
        profile(new,outcomes=True)


@pytest.mark.parametrize("tied",[True,False])
def test_physical_readout_crossing_closes_and_distinguishes_tied_storage(tmp_path,monkeypatch,tied):
    import json
    from types import SimpleNamespace
    import torch
    from transformers import GPT2Config,GPT2LMHeadModel
    from atlas_runtime.cooperative_lineage import digest
    from atlas_runtime.material_reversal_routes import routes
    from atlas_runtime.model_identity import state_sha256
    from atlas_runtime.state_response_bank import measure
    from atlas_runtime.weight_coordinates import WeightCoordinates
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    torch.manual_seed(3125)
    model=GPT2LMHeadModel(GPT2Config(vocab_size=13,n_embd=12,n_head=3,n_layer=1,bos_token_id=0,
                                  eos_token_id=0,n_positions=12,tie_word_embeddings=tied)).eval()
    loaded=SimpleNamespace(model=model,graph_execution=None)
    # A constant across the hidden dimension is removed by GPT-2's layer normalization.
    axes=[dict(parameter="lm_head.weight",start=12,stop=24,scale=.12,direction=[1.,-1.]*6)]
    parent=state_sha256(model,1024)
    with WeightCoordinates(model,axes,4) as journal:
        journal.apply([1.]); candidate=digest(journal.receipts())
    raw=json.dumps(dict(document="known",tokens=[1,4,1,3,1,5])).encode()+b"\n"
    file=tmp_path/"x.jsonl";file.write_bytes(raw)
    doc=dict(path=str(file),sha256=hashlib.sha256(raw).hexdigest())
    edit=dict(axes=axes,candidate_point=[1.],expected_base_digest=parent,expected_candidate_sha256=candidate)
    q=dict(edit=edit,documents=doc,amplitudes=[0.,1.],sequence_block=4,vocab_block=5,tile_elements=4,
           fingerprint_chunk_bytes=1024,prefix_shape="fixed_blocks",control_sequences=[[1,4,1,3]],
           control_max_abs_nll_error=.0001,bank_path=str(tmp_path/"bank.npz"))
    observed=measure(loaded,q,"cpu")
    bank=dict(**observed["bank"],parent_sha256=parent,edit_sha256=candidate,panel_sha256=doc["sha256"])
    contrast=[dict(amplitudes=[0.,1.],tree={"action":a}) for a in (1.,0.)]
    record=routes(loaded,dict(q,documents=["known"],contrast=contrast,document_file=doc,bank=bank,
                              max_replay_error=2e-6),"cpu")
    row=record["documents"]["known"]
    assert record["tied_input_output_storage"]==tied and state_sha256(model,1024)==parent
    assert row["symmetric_readout"]+row["symmetric_upstream"]==pytest.approx(row["paired"],abs=2e-6)
    if tied:
        assert abs(row["symmetric_upstream"])>1e-5
    else:
        assert row["symmetric_upstream"]==0.


def test_independent_role_has_distinct_identity_and_restores_original_shared_parameter(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    import torch
    from transformers import GPT2Config,GPT2LMHeadModel
    from atlas_runtime.cooperative_lineage import digest
    from atlas_runtime.model_identity import state_sha256
    from atlas_runtime.readout_role_confirmation import confirm
    from atlas_runtime.weight_coordinates import WeightCoordinates
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    torch.manual_seed(461)
    m=GPT2LMHeadModel(GPT2Config(vocab_size=17,n_embd=8,n_head=2,n_layer=1,bos_token_id=0,
                                  eos_token_id=0,n_positions=12,tie_word_embeddings=True)).eval()
    loaded=SimpleNamespace(model=m,graph_execution=None);orig=m.get_input_embeddings().weight
    axes=[dict(parameter="lm_head.weight",start=8,stop=16,direction=[1.,-1.]*4,scale=.2)]
    initial=state_sha256(m,1024)
    with WeightCoordinates(m,axes,4) as journal:
        journal.apply([1.]);candidate=digest(journal.receipts())
    toks=[[1,2,1,7,3],[4,1,6,2,4]]
    raw=b"".join((json.dumps(dict(document=str(i),tokens=s))+"\n").encode() for i,s in enumerate(toks))
    f=tmp_path/"data.jsonl"; f.write_bytes(raw)
    q=dict(edit=dict(axes=axes,candidate_point=[1.],expected_base_digest=initial,expected_candidate_sha256=candidate),
           documents=dict(path=str(f),sha256=hashlib.sha256(raw).hexdigest()),control_sequences=[[1,2,1,3]],
           amplitudes=[0.,1.],sequence_block=3,vocab_block=5,fingerprint_chunk_bytes=1024,tile_elements=4,
           tied_bank_path=str(tmp_path/"tied.npz"),independent_bank_path=str(tmp_path/"detached.npz"),
           prefix_shape="fixed_blocks",control_max_abs_nll_error=.0001,primary="actual",
           policies={"actual":dict(amplitudes=[0.,1.],tree={"action":1.})},materials={"science":["0","1"]},
           bootstrap=dict(draws=32,level=.95,seed=50))
    result=confirm(loaded,q,"cpu")
    assert result["retied_parent_verified"] and result["role"]["independent_parent"]!=initial
    assert state_sha256(m,1024)==initial and orig is m.get_output_embeddings().weight
    assert result["tied"]["parent_sha256"]==initial and result["readout_only"]["parent_sha256"]!=initial
    assert result["physical_receipts_equal"] and result["parent_state_features_equal"]
    assert any(abs(row["readout_vs_tied"])>1e-6 for row in result["policies"]["actual"]["docs"].values())
