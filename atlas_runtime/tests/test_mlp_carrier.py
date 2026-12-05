import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.mlp_carrier import measure
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.weight_coordinates import WeightCoordinates


class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dictionary=torch.nn.Embedding(3,2)
        self.branch=torch.nn.Sequential(torch.nn.Linear(2,3),torch.nn.ReLU(),torch.nn.Linear(3,2))
        self.reading=torch.nn.Linear(2,3)
        with torch.no_grad():
            self.dictionary.weight.copy_(torch.tensor([[-.5,1],[0,-1],[1,.5]]))
            self.branch[0].weight.copy_(torch.tensor([[1,0],[0,1],[1,1.]]))
            self.branch[0].bias.zero_()
            self.branch[2].weight.copy_(torch.tensor([[1.,0,1],[0,2,1]]))
            self.branch[2].bias.zero_()
    def forward(self,input_ids,use_cache=False):
        return SimpleNamespace(logits=self.reading(self.branch(self.dictionary(input_ids))))


def test_bias_shifts_thresholds_in_actual_channels_and_negative_control_changes_column(tmp_path,monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    net=Network().eval();parent=state_sha256(net,32)
    loaded=SimpleNamespace(model=net,graph_execution=None)
    axes=[dict(parameter="branch.0.bias",start=0,stop=2,direction=[1.,-.25])]
    with WeightCoordinates(net,axes,7) as journal:
        journal.apply([1]);candidate=digest(journal.receipts())
    raw=b'{"document":"plane","tokens":[0,1,2,0]}\n'
    path=tmp_path/"points";path.write_bytes(raw)
    req=dict(edit=dict(axes=axes,candidate_point=[1],expected_base_digest=parent,expected_candidate_sha256=candidate),
             fingerprint_chunk_bytes=32,tile_elements=1,control_tolerance=1e-6,inspect_positions=[1],
             panels={"known":dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),documents=["plane"])})
    report=measure(loaded,req,"cpu")
    assert report["bindings"]==dict(detector="branch.0",activation="branch.1",writer="branch.2",branch="branch")
    assert report["forward_calls"]==5 and report["documents"][0]["reconstruction_max_error"]==0
    assert report["documents"][0]["permuted_reconstruction_error"]==0
    assert report["documents"][0]["wrong_columns_vs_true_error"]>1
    assert report["per_material"]["known/position_1"]["mean_delta_activation"]==[.5,-.25]
    assert report["parent_restored"] and state_sha256(net,32)==parent
    req["edit"]["expected_candidate_sha256"]="wrong"
    with pytest.raises(ValueError,match="bias intervention"):measure(loaded,req,"cpu")
    assert state_sha256(net,32)==parent
