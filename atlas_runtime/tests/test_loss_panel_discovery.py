from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.special import logsumexp

from atlas_runtime.forward_observe import run_observation
from atlas_runtime.loss_panel import compare
from atlas_runtime.target_shift_radius import measure


class Heads(torch.nn.Module):
    def __init__(self, ambiguous=False):
        super().__init__()
        self.ambiguous=ambiguous

    def forward(self,input_ids):
        x=torch.stack((input_ids.float(),-input_ids.float()),-1)
        return {"hidden readout": [x],"aux":x if self.ambiguous else x.mean(-1)}


def observe(ambiguous):
    consumer={"shape":[1,None,2],"project":{"name":"categorical_log_scores","options":{
        "temperatures":{"unit":1,"cold":.75},"observations":[
            {"document":"a","material":"m1","index":[0,0],"target":0},
            {"document":"b","material":"m2","index":[0,1],"target":1}]}}}
    return run_observation(SimpleNamespace(model=Heads(ambiguous).eval()),{
        "input_ids":[1,2],"consumers":{"held_out":consumer}},"cpu")["consumers"]["held_out"]


def test_unknown_single_readout_by_shape_and_independent_log_losses():
    row=observe(False)
    assert row["matched_path"]==["hidden readout",0]
    panel=row["projection"]
    assert panel["numeric_payload_bytes"]==32
    expected=[logsumexp([1,-1])-1,logsumexp([2,-2])+2]
    np.testing.assert_allclose([e["losses"]["unit"] for e in panel["observations"]],expected,atol=1e-14)
    contrasts=compare(panel,"cold","unit")
    proof=measure({"loss_changes":contrasts,"reference_weights":{"m1":1,"m2":1}})
    assert proof["outcome_labels"]==["m1","m2"]
    assert proof["first_at_or_above"]["tv"]["value"]>0


def test_same_shape_outputs_require_an_identifiable_path():
    row=observe(True)
    assert row["status"]=="ambiguous"
    assert "projection" not in row
