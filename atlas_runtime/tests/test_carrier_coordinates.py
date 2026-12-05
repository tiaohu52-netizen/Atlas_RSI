from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.carrier_coordinates import study
from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.weight_coordinates import WeightCoordinates


class Codebook(torch.nn.Module):
    def __init__(self, tied):
        super().__init__()
        self.emb=torch.nn.Embedding(5,3)
        self.head=torch.nn.Linear(3,5)
        if tied:
            self.head.weight=self.emb.weight
        self.config=SimpleNamespace(vocab_size=5)

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.head

    def forward(self,input_ids):
        return SimpleNamespace(logits=self.head(self.emb(input_ids).cumsum(1)))


@pytest.mark.parametrize("tied",[True,False])
def test_native_rows_can_be_relabelled_but_wrong_edit_changes_the_function(tmp_path,monkeypatch,tied):
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    with torch.random.fork_rng():
        torch.manual_seed(8127)
        model=Codebook(tied)
    loaded=SimpleNamespace(model=model,meta={})
    parent=state_sha256(model,64)
    axes=[dict(parameter="head.weight",start=s,stop=s+3,direction=d) for s,d in
          ((0,[.5,0.,1.]),(6,[0.,-.2,.3]),(9,[1.,0.,.1]))]
    with WeightCoordinates(model,axes,3) as j:
        j.apply([1.]*3)
        identity=digest(j.receipts())
    req=dict(panel=[dict(prefix=[0,1],target=2,document="d",group="a"),dict(prefix=[2,4],target=1,document="e",group="b")],
         edit=dict(axes=axes,candidate_point=[1.]*3,expected_base_digest=parent,expected_candidate_sha256=identity),
         tile_elements=8,row_seed=14,feature_seed=7,microbatch=2,fingerprint_chunk_bytes=64)
    r=study(loaded,req,"cpu")
    assert r["shared_input_output"]==tied and r["stored_state_restored"] and r["forwards"]==9
    assert r["relabel_max_abs"]["parent"]<1e-6 and r["relabel_max_abs"]["mapped"]<1e-6
    assert r["relabel_max_abs"]["wrong_row"]>.01
    assert r["norms"]["measured"]==pytest.approx(r["norms"]["feature_shuffle"],abs=1e-6)
    assert 0<=r["orientation"]["increment_energy_parallel_to_original_rows"]<=1
    assert r["by_arm"]["parent_output_scores_shuffled"]["b"]["mean_delta_nll"]==pytest.approx(0,abs=1e-6)
    assert state_sha256(model,64)==parent
    req["edit"]["expected_candidate_sha256"]="incorrect"
    with pytest.raises(ValueError,match="physical"):
        study(loaded,req,"cpu")
    assert state_sha256(model,64)==parent
