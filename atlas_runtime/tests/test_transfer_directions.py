from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.transfer_ablation import ablate
from atlas_runtime.transfer_directions import common_descent, coordinate_axes, solve
from atlas_runtime.transfer_fit import acquire
from atlas_runtime.transfer_gradients import document_mean, PanelReader
from atlas_runtime.weight_coordinates import WeightCoordinates


class BiasModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(4,dtype=torch.float64),requires_grad=False)

    def forward(self,input_ids,logits_to_keep=0):
        length = logits_to_keep or input_ids.shape[1]
        return {"logits":self.bias.view(1,1,-1).expand(len(input_ids),length,-1)}


def rows(prefix):
    return [dict(prefix=[2]*(k+1),target=(doc+k)%2,document=prefix+str(doc),group=str(k))
            for doc in range(4) for k in range(2)]


def test_explicit_vector_ranges_are_bitwise_replayable_and_rollback(tmp_path,monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    model=BiasModel()
    space=[("bias",0),("bias",1),("bias",2),("bias",3)]
    axes=coordinate_axes(space,[.5,.7,0.,-1.2])
    assert len(axes)==2
    readings=[]
    for tile in (1,5):
        with WeightCoordinates(model,axes,tile) as journal:
            journal.apply([2.]*len(axes))
            assert model.bias.tolist()==[1.,1.4,0.,-2.4]
            readings.append(journal.receipts())
        assert model.bias.abs().sum()==0
    assert readings[0]==readings[1]
    with pytest.raises(ValueError):
        WeightCoordinates(model,[dict(axes[0],direction=[1])],4)
    with pytest.raises(ValueError):
        WeightCoordinates(model,[dict(axes[0],seed=4)],4)


def test_common_descent_and_document_equal_gradients(tmp_path):
    direction,weights,gap=common_descent([[1,0],[0,2]],64)
    np.testing.assert_allclose(direction,[-.8,-.4])
    np.testing.assert_allclose(weights,[.8,.2]);assert gap<1e-12
    assert document_mean([{"document":"a"},{"document":"a"},{"document":"b"}],[1,3,8])==5
    model=BiasModel();reader=PanelReader(model,"cpu",3)
    panel=[dict(prefix=[0],target=y,document=d) for y,d in ((0,"a"),(0,"a"),(1,"b"))]
    grads=reader.gradient_panel(panel,[["all"]]*3,["bias"],[[0,1,2,3]])["all"]
    np.testing.assert_allclose(grads,[-.25,-.25,.25,.25])
    assert not model.bias.requires_grad and model.bias.grad is None


def test_end_to_end_decline_and_replayed_direction(tmp_path,monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    model=BiasModel();loaded=SimpleNamespace(model=model)
    old=[dict(parameter="bias",start=0,stop=4,direction=[1.,-1.,0.,0.])]
    point=[.2];parent=state_sha256(model,32)
    with WeightCoordinates(model,old,2) as path:
        path.apply(point);ident=digest(path.receipts())
    legacy=dict(axes=old,candidate=point,base_model_digest=parent,candidate_edits_sha256=ident)
    req=dict(fit=rows("fit"),selection=rows("sel"),legacy=legacy,max_coordinates=10,
             microbatch=3,tile_elements=2,fingerprint_chunk_bytes=32)
    fit=acquire(loaded,req,"cpu")
    raw=dict(parent_sha256=parent,original_edits_sha256=ident,axes=old,point=point,
             blocks=old,masks=[dict(point=[.2],by_stratum=dict(harmed=.21,preserved_or_improved=-.19))])
    req.update(fit_readings=fit,handoff=raw,scales=[.5,1.],solver_iterations=64,
               recursion=dict(trials=20,depth=3,seed=1,virtual_trials=5),domains=["local"],shortlist=10)
    result=solve(loaded,req,"cpu")
    assert result["passes_all_selection_groups"] and result["selected"]["selection"]["all"]<0
    assert result["stages"][0]["recursion"]["virtual_calls"]>0
    assert state_sha256(model,32)==parent and not list(tmp_path.iterdir())
    with WeightCoordinates(model,result["axes"],1) as path:
        path.apply(result["candidate_point"])
        assert digest(path.receipts())==result["expected_candidate_sha256"]
    ctrl=ablate(loaded,dict(req,frozen=result,region=old,gradient_groups={"mean":["all"]}))["mean"]
    assert abs(ctrl["relative_norm_error"])<1e-12
    assert ctrl["reference_candidate_sha256"]==result["expected_candidate_sha256"]
    with pytest.raises(ValueError,match="overlap"):
        solve(loaded,dict(req,selection=req["fit"]),"cpu")
    with pytest.raises(ValueError,match="different"):
        solve(loaded,dict(req,handoff=dict(raw,parent_sha256="stale")),"cpu")
    assert model.training and not model.bias.requires_grad


def test_dense_training_requires_a_consistent_document():
    reader=PanelReader(BiasModel(),"cpu",2)
    with pytest.raises(ValueError,match="contiguous"):
        reader.dense_gradient([dict(document="same",prefix=[0],target=1),dict(document="same",prefix=[0,2],target=2)],
                              ["bias"],[[0,1,2,3]])
