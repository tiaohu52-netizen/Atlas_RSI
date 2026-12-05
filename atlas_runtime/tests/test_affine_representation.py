from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.affine_observation import extract
from atlas_runtime.adapters.rational_state import RationalStateAdapter
from atlas_runtime.linear_equivalence import compare, number
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.specimens.linear_model import read_definition


class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.coord=torch.nn.Linear(2,2)
        with torch.no_grad():
            self.coord.weight.copy_(torch.tensor([[.5,-1.],[1.,.25]]))
            self.coord.bias.copy_(torch.tensor([.25,-.125]))

    def forward(self,x):
        return self.coord(x)


def setup_study(tmp_path):
    model=Projection().eval()
    loaded=SimpleNamespace(model=model,meta={})
    req=dict(module="coord",rows=[1,0],weight_layout="out_in",axes=[dict(parameter="coord.bias",start=0,stop=1,scale=.125)],
             tile_elements=1,journal="cpu",cases=[dict(inputs={"x":[[.25,.125]]},position=[0])],
             arms={"base":[0],"edited":[1]},initial="base",alternative_output=0,directory=str(tmp_path))
    return loaded,req


def test_extract_reloads_exact_standalone_model_and_replays_without_backend(tmp_path):
    loaded,req=setup_study(tmp_path)
    before=state_sha256(loaded.model,4)
    result=extract(loaded,req,"cpu")
    paths=result["artifacts"]
    assert before==state_sha256(loaded.model,4) and result["forward_calls"]==2
    assert all(x["maximum_absolute_error"]==0 for obs in result["observations"].values() for x in obs)
    assert compare(read_definition({"path":paths["left"]}),read_definition({"path":paths["right"]}))["status"]=="equivalent"
    assert compare(result["left"],result["alternative"])["status"]=="different"
    adapter=RationalStateAdapter()
    assert adapter.claims_artifact(paths["right"])
    math_model=adapter.load(paths["right"]).model
    combo={"origin":"5/8","unit-0":"1/4","unit-1":"1/8"}
    assert number(math_model.forward(combo,["edited","edited"])["0"])==Fraction(3,8)
    assert number(math_model.forward(combo,["edited","base"])["0"])==Fraction(1,4)
    surface=math_model.atlas_experiment_surface({"initial_state":combo,"action_sequence":["base","edited","base"]})
    assert surface.observe([surface.axes[1]]) != surface.observe(surface.axes)
    assert surface.forward_calls()==2


@pytest.mark.parametrize("kind",["missing_visit","stale_receipt","bad_input","stale_parent"])
def test_extraction_failure_restores_bits_and_removes_hooks(tmp_path,kind):
    loaded,req=setup_study(tmp_path)
    before=state_sha256(loaded.model,4)
    if kind=="missing_visit":
        req["cases"][0]["visit"]=3
    elif kind=="stale_receipt":
        req["expected_edits_sha256"]={"edited":"different"}
    elif kind=="bad_input":
        req["cases"][0]["inputs"]={"wrong":[1]}
    else:
        req["expected_parent_sha256"]="different"
    with pytest.raises((TypeError,ValueError)):
        extract(loaded,req,"cpu")
    assert state_sha256(loaded.model,4)==before and not loaded.model.coord._forward_hooks and not list(tmp_path.iterdir())
