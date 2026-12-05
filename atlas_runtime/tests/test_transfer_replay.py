from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.resident_research import apply_direction
from atlas_runtime.weight_coordinates import WeightCoordinates


def test_frozen_coordinates_require_same_parent_and_exact_stored_writes(tmp_path,monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    model=torch.nn.Linear(3,1,bias=False)
    with torch.no_grad():
        model.weight.fill_(1.)
    state=model.weight.detach().clone()
    live=SimpleNamespace(model=model,weight_chain="chain",base_model_digest="base",weight_digest_kind="torch_state_sha256")
    axes=[dict(parameter="weight",scale=.5)]
    with WeightCoordinates(model,axes,2) as j:
        j.apply([-1])
        signature=digest(j.receipts())
    q=dict(axes=axes,candidate_point=[-1],expected_base_digest="base",expected_weight_chain="chain",
           expected_candidate_sha256=signature,tile_elements=1)
    assert not apply_direction(live,q)["committed"]
    for replacement in ({"expected_weight_chain":"stale"},{"expected_candidate_sha256":"wrong"}):
        with pytest.raises(ValueError):
            apply_direction(live,dict(q,commit=True,**replacement))
        assert torch.equal(model.weight,state)
    assert apply_direction(live,dict(q,commit=True))["committed"]
    assert torch.equal(model.weight,state-.5)


def test_independent_graph_detects_observationally_equal_response_with_wrong_edit_mapping(tmp_path,monkeypatch):
    onnx = pytest.importorskip(
        "onnx",
        reason="ONNX 独立图对照需要 onnx 运行时；本机未装（可选后端缺失 ⇒ Atlas 口径是 needs_backend，不是测试失败）")
    from onnx import helper as h, TensorProto as T, numpy_helper
    import numpy as np
    from atlas_runtime.graph_correspondence import compare
    from atlas_runtime.adapters.base import Loaded

    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gain=torch.nn.Parameter(torch.tensor([3.]))
        def forward(self,x):
            return {"score":x*self.gain}
    model=Scale()
    loaded=Loaded(model=model,manifest={},meta={})
    # decoy and gain start at the same bytes. Only the latter is on the output path.
    graph=h.make_graph([h.make_node("Mul",["x","gain"],["z"])],"regression",
        [h.make_tensor_value_info("x",T.FLOAT,[1])],[h.make_tensor_value_info("z",T.FLOAT,[1])],
        initializer=[numpy_helper.from_array(np.array([3.],dtype=np.float32),n) for n in ("gain","decoy")])
    path=tmp_path/"simple.onnx"
    onnx.save(h.make_model(graph),path)
    q=dict(graph=str(path),axes=[dict(parameter="gain",scale=1)],tile_elements=2,points={"perturbed":[1]},
           cases=[dict(id="test",inputs={"x":[2.]})],parameter_map={"gain":"gain"},input_map={"x":"x"},
           output_path=["score"],graph_output="z",output_tolerance=0,effect_tolerance=0)
    ok=compare(loaded,q,"cpu")
    assert ok["within_tolerances"] and ok["unmodified_graph_control_error"]==2
    wrong=compare(loaded,dict(q,parameter_map={"gain":"decoy"}),"cpu")
    assert wrong["cases"][0]["baseline"]["max_abs"]==0 and wrong["max_effect_error"]==2
    assert not wrong["within_tolerances"] and model.gain.item()==3
