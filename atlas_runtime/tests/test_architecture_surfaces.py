from types import SimpleNamespace

import pytest
import torch

from atlas_runtime import adapters
from atlas_runtime.model_exploration import explore
from atlas_runtime.specimens.readouts import child
from atlas_runtime.specimens.surfaces import discover
from examples.architecture_studies import emit, onnx_mlp


class Worker:
    device = "cpu"

    def load(self, path):
        return adapters.load(path, device=self.device)

    def unload(self, path):
        pass


@pytest.fixture(scope="module")
def studies(tmp_path_factory):
    folder = tmp_path_factory.mktemp("new-graphs")
    models = emit(folder, seed=77, width=7, horizons=4, channels=2)
    return folder, models


def measure(path, tmp, **settings):
    return explore(Worker(), dict(id="test", model=str(path), trials=24, experiment=settings, specimen_dir=tmp))


def independent_read(module, report, trial):
    specimen = report["experiment"]["specimen"]
    inputs = {}
    for k, desc in specimen["reference"]["inputs"].items():
        dt = getattr(torch, desc["dtype"].removeprefix("torch."))
        inputs[k] = torch.tensor(desc["values"], dtype=dt)
    for name in trial["changed"]:
        k, _, index = name.rpartition("[")
        index = int(index[:-1])
        other = torch.tensor(specimen["reference"]["alternatives"][k]["values"], dtype=inputs[k].dtype)
        inputs[k].view(-1)[index] = other.view(-1)[index]
    with torch.inference_mode():
        raw = module(**inputs)
    result = []
    for leaf in specimen["readout"]["leaves"]:
        value = raw
        for key in leaf["path"]:
            value = child(value, key)
        result.extend(value.reshape(-1)[leaf["indices"]].double().tolist())
    return result


@pytest.mark.parametrize("kind", ["mlp","mtp","vision","multimodal","precision"])
def test_unregistered_scripts_respond_at_every_reported_position(studies, tmp_path, kind):
    folder, models = studies
    report = measure(folder/(kind+".artifact"), tmp_path)
    assert report.get("observation_target") == "model", report["access"]
    assert report["model_forward_calls"] <= 24
    fit = report["experiment"]["specimen"]
    paths = {tuple(leaf["path"]) for leaf in fit["readout"]["leaves"] if leaf["indices"]}
    expected = {"mlp":{()}, "mtp":{(f"offset_{i}",) for i in range(1,5)},
                "vision":{("patches",),("pooled",)}, "multimodal":{("first",),("second",),("joint",)},
                "precision":{("products",),("sum",)}}
    assert paths == expected[kind]
    for row in report["experiment"]["trials"]:
        if "observed" in row:
            assert independent_read(models[kind], report, row) == pytest.approx(row["observed"], abs=1e-6)
    if kind == "multimodal":
        assert set(report["input_search"][0]["dtypes"].values()) == {"torch.float32","torch.int64"}
        assert {x.split("[")[0] for x in fit["axes"]} == {"field", "codes"}
    if kind == "precision":
        assert set(report["model_declaration"]["storage_dtypes"]) == {"torch.float64","torch.int8","torch.bfloat16"}
        assert {leaf["dtype"] for leaf in fit["readout"]["leaves"]} == {"torch.bfloat16","torch.float64"}


@pytest.mark.parametrize("format", ["portable.graph", "exchange.graph"])
def test_same_weights_through_independent_formats(studies, tmp_path, format):
    folder, models = studies
    path = folder/format
    if format == "exchange.graph":
        pytest.importorskip("onnx")
        path = tmp_path/format
        onnx_mlp(models["mlp"], tmp_path)
    r = measure(path, tmp_path/"fits")
    assert r.get("observation_target") == "model", r["access"]
    fit = r["experiment"]["specimen"]
    for row in r["experiment"]["trials"]:
        x = torch.zeros(1, 7)
        for coord in row["changed"]:
            x.view(-1)[int(coord.split("[")[-1][:-1])] = 1
        with torch.inference_mode():
            actual = models["mlp"](x)[0]
        assert actual.tolist() == pytest.approx(row["observed"], abs=1e-6)
    if format == "exchange.graph":
        assert r["model_declaration"]["external_files"] == ["coefficients.data"]
        (tmp_path/"coefficients.data").unlink()
        missing = measure(path, tmp_path/"again")
        assert missing.get("outcome") == "undetermined" and "coefficients.data" in missing["access"]["reason"]
        assert missing["model_forward_calls"] == 0
    assert fit["readout"]["width"] == 3


def test_nested_inputs_and_position_scope():
    class Nested(torch.nn.Module):
        def forward(self, group):
            return {"logits": group["plane"] * group["ids"], "aux": (group["ids"].sum(), group["plane"])}
    base = {"group":{"ids":torch.zeros(2,dtype=torch.long),"plane":torch.zeros(2,3).T}}
    other = {"group":{"ids":torch.ones(2,dtype=torch.long),"plane":torch.ones(2,3).T}}
    surface = discover(SimpleNamespace(model=Nested()), {"max_readouts":3}, "cpu", axis_budget=2,
                       pair=(base,other,"saved typed inputs"))
    assert len(surface.axes) == 2
    surface.observe([])
    assert [r["path"] for r in surface.readout["leaves"]] == [["logits"],["aux",0],["aux",1]]
    assert all(len(r["indices"])==1 for r in surface.readout["leaves"])
    assert surface.observe(surface.axes)[1] == 1


def test_small_readout_budget_preserves_unsampled_branches():
    obj=torch.nn.Identity()
    obj.forward=lambda x: {"a":x, "b":x+1,"c":x+2}
    s=discover(SimpleNamespace(model=obj),{"max_readouts":2},"cpu",
               pair=({"x":torch.tensor([0.])},{"x":torch.tensor([1.])},"example"))
    assert s.observe([])==[0.,2.]
    assert [e["indices"] for e in s.readout["leaves"]]==[[0],[],[0]]


def test_reloaded_multihead_specimen_can_be_queried_by_original_head_and_coordinate(studies,tmp_path):
    folder,_=studies
    r=measure(folder/"mtp.artifact",tmp_path)
    fit=adapters.load(r["specimen_path"]).model
    original=fit.readout["leaves"][-1]
    coord=original["indices"][-1]
    projected=fit.atlas_experiment_surface({"output_path":original["path"],"readout_indices":[coord]})
    for inputs in ([],fit.axes):
        assert projected.observe(inputs) == (fit.forward(inputs)[original["offset"]+len(original["indices"])-1],)
    with pytest.raises(ValueError,match="not measured"):
        fit.atlas_experiment_surface({"output_path":original["path"],"readout_indices":[100000]})


def test_hf_mixed_precision_uses_the_original_tensor_values(tmp_path):
    from transformers import BertConfig, BertModel
    m = BertModel(BertConfig(vocab_size=29, hidden_size=12, num_attention_heads=3,
                  intermediate_size=19, num_hidden_layers=1)).bfloat16().eval()
    for layer in m.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.float()
            with torch.no_grad():
                layer.weight.add_(.0003)
    m.save_pretrained(tmp_path, max_shard_size="4KB")
    loaded = adapters.load(str(tmp_path), device="cpu")
    assert loaded.manifest["checkpoint_precision"]["unmatched_floating_tensors"] == []
    state = loaded.model.state_dict()
    assert all(state[n].dtype == p.dtype and torch.equal(state[n], p) for n,p in m.state_dict().items())
    with torch.inference_mode():
        x = torch.tensor([[0, 1]])
        assert torch.equal(loaded.model(x).last_hidden_state, m(x).last_hidden_state)
    cast = adapters.load(str(tmp_path), device="cpu", dtype=torch.float32)
    assert {p.dtype for p in cast.model.parameters()} == {torch.float32}


@pytest.mark.parametrize("packed", [False, True])
def test_teacher_forcing_pairs_the_right_targets_in_a_single_forward(packed):
    from examples.architecture_studies import specimens
    original = specimens()["mtp"].eval()
    class Heads(torch.nn.Module):
        calls = 0
        def forward(self, ids):
            self.calls += 1
            values = original(ids)
            return torch.stack(list(values.values()), dim=2) if packed else values
    obj=Heads()
    ids=torch.tensor([[1,3,4,7,2]])
    rules=[dict(name=str(h), input_path=["ids"], output_path=[] if packed else ["offset_"+str(h)], offset=h,
                **({"head_index":h-1, "head_axis":2} if packed else {})) for h in (1,2,3)]
    s=discover(SimpleNamespace(model=obj),{"token_targets":rules,"max_readouts":20},"cpu",
               pair=({"ids":ids},{"ids":ids.roll(1,1)},"known sequence"))
    scores=s.observe([])
    with torch.inference_mode():
        values=original(ids)
        expected=[-torch.nn.functional.cross_entropy(values["offset_"+str(h)][0,t:t+1].double(), ids[0,t+h:t+h+1]).item()
                  for h in (1,2,3) for t in range(ids.shape[1]-h)]
    assert scores == pytest.approx(expected, abs=1e-12) and obj.calls == 1
    assert s.reference["token_targets"] == rules


@pytest.mark.parametrize("joint", [False,True])
def test_unregistered_hf_vision_and_multimodal_checkpoints_choose_complete_inputs(tmp_path,joint):
    from transformers import CLIPConfig, CLIPModel, ViTConfig, ViTModel
    vision=dict(image_size=8,patch_size=2,num_channels=3,hidden_size=12,num_hidden_layers=1,
                num_attention_heads=3,intermediate_size=16)
    text=dict(vocab_size=19,hidden_size=12,num_hidden_layers=1,num_attention_heads=3,
              intermediate_size=16,max_position_embeddings=8,bos_token_id=0,eos_token_id=2,pad_token_id=1)
    m=(CLIPModel(CLIPConfig(text_config=text,vision_config=vision,projection_dim=7))
       if joint else ViTModel(ViTConfig(**vision))).eval()
    m.save_pretrained(tmp_path)
    r=measure(tmp_path,tmp_path/"fits",max_axes=2)
    assert r.get("observation_target")=="model",r["access"]
    s=r["experiment"]["specimen"]
    assert s["reference"]["inputs"]["pixel_values"]["shape"]==[1,3,8,8]
    assert s["reference"]["source"]=="declared submodel inputs and dimensions"
    if joint:
        assert {a.split("[")[0] for a in s["axes"]}=={"input_ids","pixel_values"}
        assert {leaf["path"][0] for leaf in s["readout"]["leaves"]} >= {"logits_per_text","image_embeds"}
