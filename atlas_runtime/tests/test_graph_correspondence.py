from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atlas_runtime.graph_correspondence import _accumulate, compare
from atlas_runtime.parameter_edit import ParameterEditRestoreError


class Gain(torch.nn.Module):
    def __init__(self, mutable=False):
        super().__init__()
        self.gain=torch.nn.Parameter(torch.tensor([2.]))
        self.register_buffer("counter",torch.tensor(0),persistent=False)
        self.mutable=mutable

    def forward(self,x,unused=None):
        if self.mutable:
            self.counter.add_(1)
        return x.add_(1)*self.gain


def setup_comparison(tmp_path,mutable=False):
    onnx=pytest.importorskip("onnx")
    from onnx import helper as h,TensorProto as T,numpy_helper
    def f(name):return h.make_tensor_value_info(name,T.FLOAT,[1])
    g=h.make_graph([h.make_node("Add",["x","one"],["sum"]),h.make_node("Mul",["sum","weight"],["y"])],
                   "affine",[f("x")],[f("y")],initializer=[
                   numpy_helper.from_array(np.array([1],np.float32),"one"),
                   numpy_helper.from_array(np.array([2],np.float32),"weight")])
    path=tmp_path/"model.onnx"
    onnx.save(h.make_model(g),path)
    model=Gain(mutable)
    req=dict(axes=[dict(parameter="gain",scale=.5)],points={"noop":[0],"edit":[1]},
             cases=[dict(id="r",inputs={"x":[3.]})],parameter_map={"gain":"weight"},input_map={"x":"x"},
             output_path=[],graph_output="y",graph=str(path),tile_elements=1,journal="cpu",
             output_tolerance=0.,effect_tolerance=0.)
    return SimpleNamespace(model=model,meta={}),req


def test_backends_get_independent_inputs_and_control_is_resolved_per_point(tmp_path):
    loaded,q=setup_comparison(tmp_path)
    r=compare(loaded,q,"cpu")
    assert r["within_tolerances"] and r["max_effect_error"]==0
    assert r["unmodified_graph_controls"]=={"noop":dict(unmodified_graph_effect_error=0.,distinguishable=False),
                                           "edit":dict(unmodified_graph_effect_error=2.,distinguishable=True)}
    assert r["instrumented_graph_sha256"]!=r["resolved_sha256"] and loaded.model.gain.item()==2
    report=compare(loaded,dict(q,expected_edits_sha256=r["edits_sha256"]),"cpu")
    assert report["edits_sha256"]==r["edits_sha256"]
    with pytest.raises(ValueError,match="frozen intervention"):
        compare(loaded,dict(q,expected_edits_sha256={"edit":"incorrect"}),"cpu")
    assert loaded.model.gain.item()==2


@pytest.mark.parametrize("case",["extra_port","wrong_dtype","wrong_shape"])
def test_reference_evaluator_cannot_ignore_a_mistaken_input(tmp_path,case):
    model,req=setup_comparison(tmp_path)
    if case=="extra_port":
        req["cases"][0]["inputs"]["unused"]=[1.]
        req["input_map"]["unused"]="typo"
    elif case=="wrong_dtype":
        req["cases"][0]["inputs"]["x"]=[3]
    else:
        req["cases"][0]["inputs"]["x"]=[[3.]]
    with pytest.raises(ValueError,match="ONNX"):
        compare(model,req,"cpu")
    assert model.model.gain.item()==2


def test_volatile_model_state_requires_eviction(tmp_path):
    loaded,req=setup_comparison(tmp_path,mutable=True)
    with pytest.raises(ParameterEditRestoreError):
        compare(loaded,req,"cpu")
    assert loaded.model.gain.item()==2


def test_effects_need_identical_coordinates_across_weight_states():
    a=np.ones((2,3),np.float64)
    with pytest.raises(ValueError,match="same shape"):
        _accumulate(a,a,2,baseline=(a[:1],a[:1]))
