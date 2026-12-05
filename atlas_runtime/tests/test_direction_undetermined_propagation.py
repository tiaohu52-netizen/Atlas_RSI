"""The named undetermined direction state must travel along the consumption chain, never as a reading."""
import hashlib

import numpy as np
import pytest
import torch

from atlas_runtime.state_observations import DIRECTION_FEATURE,DIRECTION_UNDETERMINED,FEATURES

INDEX=FEATURES.index(DIRECTION_FEATURE)
AMPLITUDES=[0.,1.]


def _matrix(direction_column):
    """A feature matrix whose direction column carries the given readings."""
    x=np.zeros((len(direction_column),len(FEATURES)),dtype=np.float64)
    x[:,INDEX]=np.asarray(direction_column,dtype=np.float64)
    x[:,0]=np.arange(len(direction_column),dtype=np.float64)+.5
    return x


def _policy(threshold=.5):
    """A tree that reads the direction column, so that reading decides the dose."""
    return dict(amplitudes=list(AMPLITUDES),support={},
                tree=dict(feature=DIRECTION_FEATURE,threshold=threshold,
                          low={"action":0.},high={"action":1.}))


def _bank(tmp_path,x,panel_sha):
    """A measured response bank whose features carry the named state on the direction column."""
    path=tmp_path/"bank.npz"
    np.savez(path,features=x,losses=np.zeros((len(x),len(AMPLITUDES))),offsets=np.array([0,2,4]),
             feature_names=np.asarray(FEATURES),document_ids=np.asarray(["11","22"]),
             parent_sha256="p",edit_sha256="e",panel_sha256=panel_sha,amplitudes=np.asarray(AMPLITUDES))
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                parent_sha256="p",edit_sha256="e",panel_sha256=panel_sha)


class _Body(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=torch.nn.Embedding(7,4)
    def forward(self,input_ids,use_cache=False):
        return {"h":self.emb(input_ids).cumsum(1)}


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body=_Body()
        self.head=torch.nn.Linear(4,7)
        self.head.weight=self.body.emb.weight
    def forward(self,input_ids,use_cache=False):
        return {"logits":self.head(self.body(input_ids)["h"])}


def test_the_single_entry_point_marks_and_counts_the_named_state():
    from atlas_runtime.state_observations import undetermined_direction
    x=_matrix([.2,DIRECTION_UNDETERMINED,.4,DIRECTION_UNDETERMINED])
    state=undetermined_direction(x)
    assert state["readings"]==2
    assert state["feature"]==DIRECTION_FEATURE and state["marker"]==DIRECTION_UNDETERMINED
    assert state["mask"].tolist()==[False,True,False,True]
    assert undetermined_direction(_matrix([.2,.3]))["readings"]==0
    # A surface without the direction column never carries the named state.
    other=np.zeros((2,3));other[1,0]=DIRECTION_UNDETERMINED
    assert undetermined_direction(other,["a","b","c"])["readings"]==0
    assert undetermined_direction(_matrix([DIRECTION_UNDETERMINED])[0])["mask"].tolist()==[True]


def test_state_control_refuses_to_compare_the_named_state_with_a_threshold():
    from atlas_runtime.state_control import actions,prescriptions
    x=_matrix([.2,DIRECTION_UNDETERMINED,.4,.6])
    policy=_policy()
    # Without the named state the marker sits below every threshold and decides the low branch.
    assert x[1,INDEX]<=policy["tree"]["threshold"]
    with pytest.raises(ValueError,match="undetermined"):
        actions(policy,list(FEATURES),x)
    result=prescriptions(policy,list(FEATURES),x)
    assert result["undefined"].tolist()==[False,True,False,False]
    assert result["undetermined"]["readings"]==1
    # The row without a prescription carries no finite dose either.
    assert np.isnan(result["amplitude"][1]) and result["amplitude"][3]==1.
    # A policy that never reads the direction column is not disturbed by the named state.
    constant=dict(amplitudes=list(AMPLITUDES),tree={"action":1.})
    assert actions(constant,list(FEATURES),x).tolist()==[1.,1.,1.,1.]


def test_the_direction_scale_is_fitted_without_the_named_state_and_reports_it():
    from atlas_runtime.state_feature_transport import calibrate,transform
    values=np.zeros((6,len(FEATURES)))
    values[:,0]=np.arange(6)+.5
    values[:,INDEX]=[.1,.2,.3,.4,DIRECTION_UNDETERMINED,.6]
    def record():
        return dict(feature_names=list(FEATURES),values=values.tolist(),fit_count=5,anchor_sha256="anchor",
                    parent_sha256="physical",edit_sha256="direction")
    result=calibrate(record(),record(),5)
    knots=result["mapping"]["columns"][DIRECTION_FEATURE]["target_knots"]
    assert DIRECTION_UNDETERMINED not in knots
    assert result["mapping"]["columns"][DIRECTION_FEATURE]["undetermined_excluded"]==1
    assert result["undetermined"]["fit_excluded"]==1
    # The named state travels with the reading instead of becoming a mapped number.
    mapped=transform(result["mapping"],list(FEATURES),values[4:5].tolist())
    assert mapped[0,INDEX]==DIRECTION_UNDETERMINED


def test_the_policy_audit_publishes_nothing_over_an_undetermined_reading():
    from atlas_runtime.state_policy_evaluation import Bank,audit_bank
    x=_matrix([.2,DIRECTION_UNDETERMINED,.4,.6])
    bank=Bank(x,np.zeros((len(x),len(AMPLITUDES))),np.array([0,2,4]),["11","22"],list(FEATURES),list(AMPLITUDES))
    req=dict(policy=dict(policy=_policy()),bootstrap=dict(draws=16,level=.95,seed=3))
    with pytest.raises(ValueError,match="undetermined"):
        audit_bank(bank,req)


def test_the_live_controller_refuses_to_act_on_an_undetermined_direction(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from atlas_runtime.cooperative_lineage import digest
    from atlas_runtime.model_identity import state_sha256
    from atlas_runtime.state_policy_execute import execute
    from atlas_runtime.weight_coordinates import WeightCoordinates
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    torch.manual_seed(13)
    model=_Model().eval()
    parent=state_sha256(model,64)
    # One vocabulary coordinate leaves no direction geometry, so the angle stays undetermined.
    axes=[dict(parameter="head.weight",start=4,stop=5,direction=[.25])]
    with WeightCoordinates(model,axes,2,"cpu") as journal:
        journal.apply([1]);candidate=digest(journal.receipts())
    loaded=SimpleNamespace(model=model,meta={})
    req=dict(edit=dict(axes=axes,candidate_point=[1],expected_base_digest=parent,
                       expected_candidate_sha256=candidate),
             policy=_policy(),
             steps=[{"prefix":[1,4,2],"target":3}],tile_elements=2,vocab_block=3,sequence_block=4,
             fingerprint_chunk_bytes=64,prefix_shape="fixed_blocks",
             linear_readout=dict(head="head",backbone="body",hidden=["h"]))
    with pytest.raises(ValueError,match="undetermined"):
        execute(loaded,req,"cpu")
    # A policy that never reads the direction column still sees the named state in the receipt.
    receipt=execute(loaded,dict(req,policy=dict(amplitudes=list(AMPLITUDES),tree={"action":1.})),"cpu")
    status=receipt["feature_status"][DIRECTION_FEATURE]
    assert status["state"]=="undetermined" and status["readings"]==1
    assert receipt["results"][0]["features"][DIRECTION_FEATURE]==DIRECTION_UNDETERMINED


def test_the_leaf_analysis_refuses_an_undetermined_reading(tmp_path):
    from atlas_runtime.material_reversal import leaves,profile
    x=_matrix([.2,DIRECTION_UNDETERMINED,.4,.6])
    with pytest.raises(ValueError,match="undetermined"):
        leaves(_policy(),list(FEATURES),x)
    panel=tmp_path/"panel.jsonl"
    panel.write_bytes(b'{"document":"11","tokens":[1,2,3]}\n')
    sha=hashlib.sha256(panel.read_bytes()).hexdigest()
    bank=_bank(tmp_path,x,sha)
    req=dict(bank=bank,documents=["11","22"],contrast=[_policy(),_policy()])
    with pytest.raises(ValueError,match="undetermined"):
        profile(req,outcomes=True)


def test_the_route_experiment_refuses_before_any_physical_replay(tmp_path):
    from types import SimpleNamespace
    from atlas_runtime.material_reversal_routes import routes
    x=_matrix([.2,DIRECTION_UNDETERMINED,.4,.6])
    panel=tmp_path/"panel.jsonl"
    panel.write_bytes(b'{"document":"11","tokens":[1,2,3]}\n{"document":"22","tokens":[4,5,6]}\n')
    sha=hashlib.sha256(panel.read_bytes()).hexdigest()
    bank=_bank(tmp_path,x,sha)
    req=dict(edit=dict(expected_base_digest="p",expected_candidate_sha256="e",
                       axes=[dict(parameter="head.weight",start=4,stop=5)],candidate_point=[1.]),
             bank=bank,document_file=dict(path=str(panel),sha256=sha),
             contrast=[_policy(),_policy()],documents=["11","22"],sequence_block=2,vocab_block=2,
             tile_elements=2,fingerprint_chunk_bytes=64,control_sequences=[[1,4,2]],
             max_replay_error=2e-6)
    with pytest.raises(ValueError,match="undetermined"):
        routes(SimpleNamespace(model=None),req,"cpu")
