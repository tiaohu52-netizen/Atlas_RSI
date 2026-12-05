"""The trajectory direction reading must stay undetermined when its geometry cannot decide it."""
import numpy as np
import torch

from atlas_runtime.state_observations import FEATURES,collect

DIRECTION="trajectory.direction_cosine_distance"
# The named state of an undetermined direction, outside the physical range [0,2] of the feature.
UNDETERMINED=-1.0
INDEX=FEATURES.index(DIRECTION)
RESOLVED=np.asarray([0.0,1.680120825767517,0.038712143898010254,0.578282356262207,
                     0.5160951614379883,0.2554668188095093,0.05543774366378784,
                     0.1027112603187561,0.896014392375946,0.8448630571365356,
                     0.20023024082183838,0.1932750940322876,0.6536886096000671,
                     0.8064652681350708,0.8465447425842285],dtype=np.float32)


def _state(seed=13):
    torch.manual_seed(seed)
    layer=torch.nn.Linear(11,47)
    h=torch.randn(15,11)
    ids=torch.randint(0,47,(15,))
    targets=torch.randint(0,47,(15,))
    return layer,h,ids,targets


def _undetermined(column):
    # A named state outside the physical range [0,2] of the feature, never a number in that range.
    assert np.all(column==UNDETERMINED)
    assert np.all((column<0.)|(column>2.))


def test_the_named_undetermined_state_is_declared_by_the_measurement_module():
    import atlas_runtime.state_observations as observations
    assert getattr(observations,"DIRECTION_UNDETERMINED",None)==UNDETERMINED


def test_one_edited_vocabulary_row_has_no_direction_geometry():
    layer,h,ids,targets=_state()
    delta=torch.randn(1,11)*.1
    with torch.no_grad():
        _,x=collect(h,layer,ids,targets,torch.tensor([5]),delta,
                    seq_block=5,vocab_block=4,with_features=True)
    _undetermined(x[:,INDEX])
    assert np.isfinite(x[:,:INDEX]).all() and np.isfinite(x[:,INDEX+1:]).all()


def test_direction_orthogonal_to_the_hidden_span_stays_undetermined():
    torch.manual_seed(13)
    u=torch.randn(15)
    v=torch.randn(11)
    h=(u[:,None]*v[None,:]).contiguous()
    torch.manual_seed(29)
    delta=torch.randn(2,11)*.1
    for i in range(2):
        coefficient=(delta[i]@v)/(v@v)
        delta[i]=delta[i]-coefficient*v
    torch.manual_seed(31)
    ids=torch.randint(0,47,(15,))
    targets=torch.randint(0,47,(15,))
    layer=torch.nn.Linear(11,47)
    with torch.no_grad():
        _,x=collect(h,layer,ids,targets,torch.tensor([5,15]),delta,
                    seq_block=5,vocab_block=4,with_features=True)
    _undetermined(x[:,INDEX])
    assert np.isfinite(x[:,:INDEX]).all() and np.isfinite(x[:,INDEX+1:]).all()


def test_resolved_direction_reading_is_bit_identical():
    layer,h,ids,targets=_state()
    delta=torch.randn(3,11)*.1
    with torch.no_grad():
        _,x=collect(h,layer,ids,targets,torch.tensor([5,15,37]),delta,
                    seq_block=5,vocab_block=4,with_features=True)
    assert np.array_equal(x[:,INDEX],RESOLVED)


def test_measure_declares_an_undetermined_direction_instead_of_writing_a_number(tmp_path,monkeypatch):
    import hashlib
    import json
    from types import SimpleNamespace
    from transformers import GPT2Config,GPT2LMHeadModel
    from atlas_runtime.cooperative_lineage import digest
    from atlas_runtime.model_identity import state_sha256
    from atlas_runtime.state_policy_evaluation import read_bank
    from atlas_runtime.state_response_bank import measure
    from atlas_runtime.weight_coordinates import WeightCoordinates
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    torch.manual_seed(5)
    model=GPT2LMHeadModel(GPT2Config(vocab_size=19,n_embd=12,n_head=3,n_layer=1,n_positions=24)).eval()
    loaded=SimpleNamespace(model=model,graph_execution=None)
    axes=[dict(parameter="lm_head.weight",start=12,stop=24,scale=.05)]
    parent=state_sha256(model,1024)
    with WeightCoordinates(model,axes,4) as journal:
        journal.apply([1.])
        expected=digest(journal.receipts())
    raw=json.dumps(dict(document="known",tokens=[1,7,2,8,3,6,5])).encode()+b"\n"
    panel=tmp_path/"docs.jsonl"
    panel.write_bytes(raw)
    req=dict(edit=dict(axes=axes,candidate_point=[1.],expected_base_digest=parent,
                        expected_candidate_sha256=expected),
             documents=dict(path=str(panel),sha256=hashlib.sha256(raw).hexdigest()),
             amplitudes=[0.,.5,1.],sequence_block=4,vocab_block=5,tile_elements=4,
             fingerprint_chunk_bytes=1024,prefix_shape="fixed_blocks",
             control_sequences=[[4,7,2,3,5]],control_max_abs_nll_error=.0001,
             bank_path=str(tmp_path/"result.npz"))
    result=measure(loaded,req,"cpu")
    assert DIRECTION in result["feature_status"]
    assert result["feature_status"][DIRECTION]["state"]=="undetermined"
    zero=[s for s in result["controls"] if s["amplitude"]==0.][0]
    assert zero["prefix_feature_error"]<=.0001
    assert zero["prefix_feature_undetermined"]>0
    bank=read_bank(result["bank"])
    assert DIRECTION in bank.names
    _undetermined(bank.x[:,bank.names.index(DIRECTION)])
    with np.load(req["bank_path"]) as saved:
        assert DIRECTION in saved["feature_names"].tolist()
        assert not np.isnan(saved["features"]).any()
        _undetermined(saved["features"][:,saved["feature_names"].tolist().index(DIRECTION)])
