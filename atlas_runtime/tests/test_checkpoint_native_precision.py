import base64
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from atlas_runtime import adapters


def test_worker_loading_policy_preserves_stored_precision_on_all_devices(tmp_path):
    from transformers import BertConfig, BertModel

    model = BertModel(BertConfig(vocab_size=13, hidden_size=8, num_attention_heads=2,
                      num_hidden_layers=1, intermediate_size=12)).double().eval()
    with torch.no_grad():
        model.pooler.dense.weight[0, 0] = 1 + 2**-34
    ids = torch.tensor([[1, 3, 5]])
    with torch.no_grad():
        expected = model(ids).pooler_output
    model.save_pretrained(tmp_path)
    adapter = adapters.resolve(str(tmp_path))
    default = adapter.load_kwargs("cpu")
    assert default == adapter.load_kwargs("cuda:3")
    for options in (default, {}):
        loaded = adapter.load(str(tmp_path), device="cpu", **options)
        p = loaded.model.pooler.dense.weight
        assert p.dtype == torch.float64 and p[0, 0].item() == 1 + 2**-34
        with torch.inference_mode():
            assert torch.equal(loaded.model(ids).pooler_output, expected)
    converted = adapter.load(str(tmp_path), device="cpu", dtype=torch.float32)
    assert converted.model.pooler.dense.weight[0, 0].item() == 1
    config = tmp_path/"config.json"
    spec = json.loads(config.read_bytes())
    spec["dtype"] = spec["torch_dtype"] = "float32"
    config.write_text(json.dumps(spec), encoding="utf8")
    restored = adapter.load(str(tmp_path), device="cpu")
    assert restored.model.pooler.dense.weight[0, 0].item() == 1 + 2**-34
    assert restored.manifest["checkpoint_precision"]["stored_floating_dtypes"] == ["F64"]


def test_response_sweep_observes_native_mixed_precision(tmp_path, monkeypatch):
    from transformers import GPT2Config, GPT2LMHeadModel
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"python"))
    from worker_op_response_sweep import op_response_sweep

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(67)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=23, n_embd=8, n_head=2, n_layer=1,
                                          n_positions=12, bos_token_id=0, eos_token_id=1)).bfloat16().eval()
    for module in model.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.float()
            with torch.no_grad():
                module.weight.add_(.0003)
    source = tmp_path/"model"
    model.save_pretrained(source)
    ids = torch.tensor([[4, 3, 2, 9]])
    with torch.no_grad():
        expected = model(input_ids=ids, labels=ids, use_cache=False).loss.item()
    evidence = tmp_path/"study.ndjson"
    session = SimpleNamespace(device="cpu", args=SimpleNamespace(snapshot_id=None), script_line=lambda _: "test")
    req = dict(model=str(source), cases=[dict(id="row", input_ids=ids[0].tolist(), labels=ids[0].tolist())],
               arms=[dict(id="reference", kind="baseline")], evidence_path=str(evidence))
    row, done = op_response_sweep(session, req)
    metadata = json.loads(evidence.with_suffix(".manifest.json").read_bytes())
    assert {p["name"]:p["dtype"] for p in metadata["parameters"]} == {n:str(p.dtype) for n,p in model.named_parameters()}
    value = row["bundle"]["value"]
    reading = np.frombuffer(base64.b64decode(value["data_base64"]), {"f32": "<f4", "f64": "<f8"}[value["dtype"]])
    assert reading.item() == expected and done["done"]["n_forward"] == 1
