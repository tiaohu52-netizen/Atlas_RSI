"""op=generate 端到端：observe 行里的 token / phase / cache 字段。

两条路径：

* ``synth:dense`` —— 模型的 ``generate`` 自己带 observer 循环，但没有暴露
  prefill/decode 与 KV cache；worker 必须如实给 ``needs_backend`` 原因。
* 本地 ``SmolLM2-135M`` —— 走真实 KV-cache 贪心循环；与全前缀参考逐位对账。
  模型目录不存在时 skip，不下载任何东西。
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import types

import unittest

import pytest

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("torch 未安装；真实生成用例跳过") from exc

from atlas_runtime import paths

ROOT = Path(__file__).resolve().parents[2]
WORKER_PATH = ROOT / "python" / "atlas_worker.py"


def _local_model(name):
    """本地 HF 权重目录：在 ``paths.models_dir()``（``ATLAS_MODELS_DIR`` 可覆盖）下找。

    解析不到返回 None ⇒ 真实模型用例 skip；不写死任何账户路径，也不下载任何东西。
    """
    try:
        root = paths.models_dir()
    except paths.MissingArtifact:
        return None
    cand = root / name
    return cand if cand.is_dir() else None


SMOL_MODEL = _local_model("SmolLM2-135M")


def load_worker():
    spec = importlib.util.spec_from_file_location("atlas_worker_generate_e2e", WORKER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def worker():
    return load_worker()


@pytest.fixture(scope="module")
def runner(worker):
    args = types.SimpleNamespace(device="cpu", snapshot_id="generate-e2e", rowset="",
                                 cut=0, n=1, rows="", template="", tokenizer="",
                                 seg_names="", guard_pct=92.0)
    return worker.Worker(args)


def observe_rows(out):
    return [row["observe"] for row in out if "observe" in row]


def node_rows(out, node):
    return [row for row in observe_rows(out) if row.get("node") == node]


def token_rows(out):
    return [row for row in observe_rows(out) if row.get("event") == "token"]

def test_native_forward_count_counts_prefill_and_each_decode(runner, monkeypatch):
    from atlas_runtime.tests.test_generation_loop import FakeHFModel
    model = FakeHFModel()
    loaded = types.SimpleNamespace(model=model, manifest={"config": {"vocab_size": 13}})
    monkeypatch.setattr(runner, "load", lambda *args, **kwargs: loaded)
    rows = runner.handle({"op": "generate", "model": "test", "input_ids": [1, 2],
                          "max_new_tokens": 4, "use_cache": True})
    assert rows[-1]["done"]["n_forward"] == len(model.calls) == 4


def test_unindexed_cuda_uses_current_device(runner, monkeypatch):
    from worker_inputs import same_execution_device
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    assert same_execution_device("cuda", "cuda:2")
    assert same_execution_device("cuda:2", "cuda")
    assert not same_execution_device("cuda", "cuda:0")
    assert not same_execution_device("cuda:1", "cuda:2")
    assert not same_execution_device("cpu", "cuda")


def test_synth_generate_reports_tokens_and_missing_cache(runner, tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(
        '{"nodes":[{"id":"layer0","target":"model.layers.0",'
        '"capture":"stats_only","port":"output"}]}', encoding="utf-8")
    out = runner.handle({"op": "generate", "model": "synth:dense",
                         "input_ids": [1, 2, 3], "max_new_tokens": 3,
                         "plan": str(plan)})
    tokens = token_rows(out)
    assert [row["index"] for row in tokens] == [1, 2, 3]
    assert all(row["status"] == "ok" for row in tokens)
    # 模型自己的循环没有暴露 cache：token 行不伪造 cache_len
    assert all("cache_len" not in row for row in tokens)

    phase = node_rows(out, "generation.phase")
    assert len(phase) == 1 and phase[0]["status"] == "missing"
    assert "opaque" in phase[0]["reason"]

    cache = node_rows(out, "generation.cache")
    assert len(cache) == 1 and cache[0]["status"] == "needs_backend"
    assert "opaque" in cache[0]["reason"]
    assert cache[0]["meta"]["supported"] is False

    sequence = node_rows(out, "generation.sequence")
    assert len(sequence) == 1 and len(sequence[0]["value"]) == 6
    assert sequence[0]["meta"]["cache_supported"] is False

    done = out[-1]["done"]
    assert done["n_errors"] == 0
    assert done["n_new_tokens"] == 3
    assert done["cache_supported"] is False
    assert done["cache_len"] is None
    assert done["decode_steps"] is None  # 不透明 generate：不倒推
    assert done["generation_mode"] == "model_generate"


def test_streaming_worker_emits_each_token_inside_generation(runner, monkeypatch):
    loaded = runner.load("synth:dense")
    model = loaded.model
    published = []

    def generate(input_ids, max_new_tokens, observer=None, eos_token_id=None):
        sequence = input_ids
        for i in range(max_new_tokens):
            token = i + 1
            observer.observe_token(token)
            assert [row["token"] for row in token_rows(published)] == list(range(1, token + 1))
            sequence = torch.cat((sequence, input_ids.new_tensor([[token]])), dim=1)
        return sequence

    monkeypatch.setattr(model, "generate", generate)
    monkeypatch.setattr(runner, "load", lambda *args, **kwargs: loaded)
    tail = runner.handle({"op": "generate", "model": "synth:dense", "input_ids": [4, 5],
                          "max_new_tokens": 2}, emit_observation=published.append)
    assert [row["token"] for row in token_rows(published)] == [1, 2]
    assert token_rows(tail) == []
    assert node_rows(tail, "generation.sequence")[0]["value"] == [4, 5, 1, 2]
    assert tail[-1]["done"]["n_new_tokens"] == 2


@pytest.mark.skipif(SMOL_MODEL is None,
                    reason="缺少本地 SmolLM2-135M（设 ATLAS_MODELS_DIR 指向权重根）")
def test_smollm2_generate_uses_kv_cache_and_matches_reference(runner):
    pytest.importorskip("transformers")
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    ids = [1, 2, 3, 4]
    out = runner.handle({"op": "generate", "model": "hf:" + str(SMOL_MODEL),
                         "input_ids": ids, "max_new_tokens": 3})

    tokens = token_rows(out)
    assert len(tokens) == 3
    assert [row["index"] for row in tokens] == [1, 2, 3]
    assert [row["phase"] for row in tokens] == ["prefill", "decode", "decode"]
    assert [row["cache_len"] for row in tokens] == [4, 5, 6]

    phase = node_rows(out, "generation.phase")
    assert [row["phase"] for row in phase] == ["prefill", "decode", "decode"]
    assert all(row["status"] == "ok" for row in phase)
    assert phase[0]["cache_len"] == 4 and phase[-1]["cache_len"] == 6

    cache = node_rows(out, "generation.cache")
    assert len(cache) == 1
    assert cache[0]["status"] == "ok"
    assert cache[0]["value"] == 6
    assert cache[0]["meta"]["supported"] is True
    assert cache[0]["meta"]["prefill_len"] == 4
    assert cache[0]["meta"]["decode_steps"] == 2
    assert cache[0]["meta"]["consistent"] is True

    sequence = node_rows(out, "generation.sequence")
    assert len(sequence) == 1
    generated = sequence[0]["value"]
    assert generated[:len(ids)] == ids and len(generated) == 7

    done = out[-1]["done"]
    assert done["n_errors"] == 0
    assert done["n_new_tokens"] == 3
    assert done["prefill_len"] == 4
    assert done["decode_steps"] == 2
    assert done["cache_supported"] is True
    assert done["cache_len"] == 6
    assert done["cache_consistent"] is True
    assert done["generation_mode"] == "kv_cache"

    # 全前缀重算的参考贪心必须逐位一致（真实模型上的 cache 对账）
    loaded = runner.load("hf:" + str(SMOL_MODEL))
    reference = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        for _ in range(3):
            logits = loaded.model(input_ids=reference, use_cache=False).logits[:, -1, :]
            reference = torch.cat([reference, logits.argmax(dim=-1, keepdim=True)], dim=1)
    assert generated == reference[0].tolist()
