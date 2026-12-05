import numpy as np
import pytest

from atlas_runtime.state_feature_transport import calibrate,transform
from atlas_runtime.transport_readout import relative_metrics


def record(names,values):
    return dict(feature_names=names,values=values,fit_count=5,anchor_sha256="anchor",
                parent_sha256="physical",edit_sha256="direction")


def test_marginal_transport_uses_frozen_training_prefixes_and_feature_identity():
    src=record(["a","b"],[[i,7] for i in range(5)]+[[3.5,17]])
    tgt=record(["b","a"],[[2,2*i+1] for i in range(5)]+[[20,8]])
    result=calibrate(src,tgt,5)
    m=result["mapping"]
    assert m["columns"]["b"]["status"]=="target_constant"
    assert transform(m,["b","a"],[[20,8]]).tolist()==[[20,3.5]]
    assert result["holdout"]["a"]["mapped_rmse"]==0
    assert result["holdout"]["b"]["target_holdout_outside_fit"]==1
    # Arbitrarily different new observations do not participate in fitting.
    tgt["values"][-1]=[-300,2000]
    src["values"][-1]=[1859,999]
    assert calibrate(src,tgt,5)["map_sha256"]==result["map_sha256"]
    with pytest.raises(ValueError,match="feature"):
        transform(m,["wrong","a"],[[1,2]])


def test_ties_clipping_and_misaligned_anchors():
    src=record(["s"],[[x] for x in [0,1,2,3,4,5]])
    tgt=record(["s"],[[x] for x in [2,2,2,4,6,20]])
    m=calibrate(src,tgt,5)["mapping"]
    assert transform(m,["s"],[[2],[4],[100]]).ravel().tolist()==[1,3,4]
    tgt["anchor_sha256"]="other"
    with pytest.raises(ValueError,match="different"):
        calibrate(src,tgt,5)


def test_conditional_logodds_are_invariant_to_each_prefix_own_constant():
    z=np.array([[12.,10.,7.],[-3.,1.,42.]])
    mask=np.array([[True,False,True],[True,True,True]])
    assert relative_metrics(z,z+np.array([[1000.],[-51.]]),mask)["rmse"]<1e-13


def test_observed_tail_features_keep_full_causal_context_and_restore_parent(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import torch
    from atlas_runtime.tests.test_transport_readout import Network,tokenizer
    from atlas_runtime.cooperative_lineage import digest
    from atlas_runtime.model_identity import state_sha256
    from atlas_runtime.state_feature_transport import observe
    from atlas_runtime.weight_coordinates import WeightCoordinates
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    _,path=tokenizer(tmp_path,"chars",dict(a=0,b=1,c=2,d=3))
    model=Network(torch.eye(4))
    axes=[dict(parameter="head.weight",start=4,stop=8,direction=[-.2,.1,.05,.3])]
    with WeightCoordinates(model,axes,4) as j:
        j.apply([1])
        signature=digest(j.receipts())
    before=state_sha256(model,64)
    q=dict(edit=dict(axes=axes,candidate_point=[1],expected_base_digest=before,expected_candidate_sha256=signature),
           anchors={"fit":[dict(document="1",text="abcabd"),dict(document="2",text="bdcbda")],
                    "holdout":[dict(document="3",text="aabccdd")]},
           tokenizer=str(path),max_control_error=1e-6,fingerprint_chunk_bytes=64,tile_elements=4,
           linear_readout=dict(head="head",backbone="body",hidden=["h"]),sequence_block=3,vocab_block=2)
    loaded=SimpleNamespace(model=model,meta={})
    expected=observe(loaded,q,"cpu")
    check=observe(loaded,dict(q,projection_history=2,max_feature_error=1e-5),"cpu")
    np.testing.assert_allclose(expected["values"],check["values"],atol=1e-6)
    assert check["external_targets_read"]==0 and check["backbone_input_positions"]==19
    assert check["dense_control_errors"]==[0,0] and state_sha256(model,64)==before
    fixed=observe(loaded,dict(q,prefix_shape="fixed_blocks",padding_id=2),"cpu")
    np.testing.assert_allclose(expected["values"],fixed["values"],atol=1e-6)
    assert fixed["backbone_calls"]>expected["backbone_calls"] and fixed["projection_history"] is None
    assert fixed["dense_control_errors"]==[0,0] and state_sha256(model,64)==before
