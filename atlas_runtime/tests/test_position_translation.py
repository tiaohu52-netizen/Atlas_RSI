from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.position_translation import run
from atlas_runtime.specimen_obligations import run as obligation_run
from atlas_runtime.weight_coordinates import WeightCoordinates


class Positional(torch.nn.Module):
    def __init__(self, absolute):
        super().__init__()
        self.readout=torch.nn.Linear(2,3,bias=False)
        self.config=SimpleNamespace(vocab_size=3)
        self.absolute=absolute

    def forward(self,input_ids,position_ids=None):
        if position_ids is None:
            position_ids=torch.arange(input_ids.shape[1],device=input_ids.device)[None,:].expand_as(input_ids)
        coordinates=torch.stack([input_ids.float(),position_ids.float()*self.absolute],dim=-1)
        return SimpleNamespace(logits=self.readout(coordinates))


@pytest.mark.parametrize("absolute",[False,True])
def test_shift_effect_requires_position_dependence_and_excludes_length(absolute,tmp_path,monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    model=Positional(absolute)
    model.readout.weight.data.zero_()
    loaded=SimpleNamespace(model=model,meta={})
    parent=state_sha256(model,32)
    axes=[dict(parameter="readout.weight",start=1,stop=2,scale=1.)]
    with WeightCoordinates(model,axes,2) as j:
        j.apply([1.])
        edge=digest(j.receipts())
    q=dict(position_offsets=[1,5],edit=dict(axes=axes,candidate_point=[1],expected_base_digest=parent,expected_candidate_sha256=edge),
        microbatch=2,tile_elements=2,fingerprint_chunk_bytes=32,control_tolerance=0,
        panel=[dict(prefix=[0,1],target=0,document="d",group="same")])
    result=run(loaded,q,"cpu")
    assert result["explicit_zero_max_error"]==0 and result["forwards"]==8
    assert state_sha256(model,32)==parent


def test_the_position_offset_obligation_is_locally_closed(tmp_path,monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    assert obligation_run("position_translation_effect")["status"]=="locally_closed"
