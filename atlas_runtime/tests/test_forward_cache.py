import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from atlas_runtime.forward_cache import ForwardCache, cache_key, forward_identity, put_blob


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def test_reopens_entries_and_deduplicates_objects(tmp_path):
    root = tmp_path / "shared"
    cache = ForwardCache(root, max_bytes=4096)
    keys = [cache_key("execution", [1, 2], name) for name in ("x", "y")]
    raw = b"actual bytes"
    blobs = {digest(raw): raw}
    for key in keys:
        assert cache.remember(key, {"shape": [len(raw)], "digest": digest(raw)}, blobs)

    code = (
        "import json, sys; from atlas_runtime.forward_cache import ForwardCache; "
        "value, blobs = ForwardCache(sys.argv[1]).lookup(sys.argv[2]); "
        "print(json.dumps([value, {k:v.decode() for k,v in blobs.items()}]))"
    )
    result = subprocess.run([sys.executable, "-B", "-c", code, str(root), keys[0]],
                            check=True, capture_output=True, text=True)
    assert json.loads(result.stdout) == [{"shape": [len(raw)], "digest": digest(raw)},
                                        {digest(raw): raw.decode()}]
    stored = list(root.glob("forward-cache-v1/objects/*/*"))
    assert [p.stat().st_size for p in stored] == [len(raw)]
    stored[0].write_bytes(b"corrupt")
    assert cache.lookup(keys[0]) is None
    assert cache.remember(keys[0], {"shape": [len(raw)], "digest": digest(raw)}, blobs)
    assert cache.lookup(keys[0])[1] == blobs


def test_budget_reclaims_cache_objects_and_leaves_published_artifact(tmp_path):
    root = tmp_path / "shared"
    first, second = b"1" * 660, b"2" * 660
    keys = [cache_key("execution", [i], "x") for i in (1, 2, 3)]
    cache = ForwardCache(root, max_bytes=1400)
    durably_published = put_blob(root, first)
    assert durably_published == digest(first)
    assert cache.remember(keys[0], {"dtype": "u8"}, {digest(first): first})
    assert cache.remember(keys[1], {"dtype": "u8"}, {digest(second): second})
    assert cache.lookup(keys[0]) is None
    assert cache.lookup(keys[1])[1] == {digest(second): second}
    assert len(list(root.glob("forward-cache-v1/objects/*/*"))) == 1
    assert sum(p.stat().st_size for p in (root / "forward-cache-v1").rglob("*")
               if p.is_file()) <= 1400
    assert not cache.remember(keys[2], {"oversized": "x" * 1500}, {})
    assert cache.lookup(keys[1]) is not None
    assert (root / "objects" / durably_published[7:9] / durably_published[7:]).read_bytes() == first


def test_key_binds_execution_frame_and_projection():
    execution = {"model": "a", "revision": "current", "device": "cpu"}
    frame = {"input_ids": [3, 4], "attention_mask": [1, 0]}
    observation = {"path": "block", "visit": 0, "slice": [1, 2]}
    base = cache_key(execution, frame, observation)
    assert base == cache_key(dict(reversed(list(execution.items()))), frame, observation)
    for name, value in [("model", "changed"), ("revision", "old"), ("device", "cuda:0")]:
        assert base != cache_key({**execution, name: value}, frame, observation)
    assert base != cache_key(execution, {**frame, "input_ids": [4, 3]}, observation)
    assert base != cache_key(execution, {**frame, "attention_mask": [1, 1]}, observation)
    assert base != cache_key(execution, frame, {**observation, "slice": [1, 3]})
    assert base != cache_key(execution, frame, {**observation, "visit": 1})


def test_two_processes_can_publish_shared_objects(tmp_path):
    root = tmp_path / "shared"
    processes = []
    code = """
import hashlib, sys
from atlas_runtime.forward_cache import ForwardCache, cache_key
root, tag = sys.argv[1:]
raw = b'large shared object' * 1024
digest = 'sha256:' + hashlib.sha256(raw).hexdigest()
cache = ForwardCache(root)
for index in range(8):
    key = cache_key('execution', [index], tag)
    assert cache.remember(key, {'digest': digest, 'name': tag}, {digest: raw})
    assert cache.lookup(key)[1][digest] == raw
"""
    for tag in ("writer A", "writer B"):
        processes.append(subprocess.Popen([sys.executable, "-B", "-c", code, str(root), tag]))
    assert [process.wait(timeout=30) for process in processes] == [0, 0]
    assert len(list(root.glob("forward-cache-v1/entries/*.json"))) == 16
    assert len(list(root.glob("forward-cache-v1/objects/*/*"))) == 1


def test_conflicting_complete_readings_invalidate_the_key(tmp_path):
    root = tmp_path / "shared"
    cache = ForwardCache(root)
    key = cache_key("execution", [1], "projection")
    assert cache.remember(key, {"dtype": "u8"}, {digest(b"a"): b"a"})
    assert not cache.remember(key, {"dtype": "u8"}, {digest(b"b"): b"b"})
    assert ForwardCache(root).lookup(key) is None
    assert not cache.remember(key, {"dtype": "u8"}, {digest(b"a"): b"a"})
    assert not list(root.glob("forward-cache-v1/objects/*/*"))


def test_interrupted_entry_publication_is_cold_and_recoverable(tmp_path, monkeypatch):
    from atlas_runtime import forward_cache as module

    cache = ForwardCache(tmp_path)
    key = cache_key("execution", [1], "projection")
    raw = b"interrupted write"
    original = module._atomic_bytes

    def interrupt(path, data):
        if path.suffix == ".json":
            raise OSError("entry publish failed")
        return original(path, data)

    with monkeypatch.context() as failure:
        failure.setattr(module, "_atomic_bytes", interrupt)
        assert not cache.remember(key, {"dtype": "u8"}, {digest(raw): raw})
    assert cache.lookup(key) is None
    assert cache.remember(key, {"count": 3}, {})
    assert cache.lookup(key) == ({"count": 3}, {})
    assert not list(tmp_path.glob("forward-cache-v1/objects/*/*"))


def test_identity_binds_resident_bits_and_runtime_and_requires_purity():
    torch = pytest.importorskip("torch")

    class Counter(torch.nn.Module):
        def forward(self, tensor):
            return tensor + torch.rand_like(tensor)

    model = torch.nn.Linear(1, 1, bias=False).eval()
    model.register_buffer("runtime_bit", torch.tensor(0), persistent=False)
    loaded = SimpleNamespace(model=model, meta={"revision": "version A"},
                             forward_cache_contract={"pure": True, "revision": "linear v1"})
    first = forward_identity(loaded, device="cpu")
    assert first is not None
    assert first == forward_identity(loaded, device="cpu")
    assert forward_identity(loaded, device="cuda") is None

    loaded.meta["revision"] = "version B"
    revised = forward_identity(loaded, device="cpu")
    assert revised != first
    with torch.no_grad():
        model.weight.add_(1)
    edited = forward_identity(loaded, device="cpu")
    assert edited is not None and edited != revised
    model.runtime_bit.add_(1)
    assert forward_identity(loaded, device="cpu") != edited
    hook = model.register_forward_hook(lambda *args: None)
    try:
        assert forward_identity(loaded, device="cpu") is None
    finally:
        hook.remove()
    model.train()
    assert forward_identity(loaded, device="cpu") is None
    assert forward_identity(SimpleNamespace(model=Counter().eval()), device="cpu") is None


def test_identity_reopens_in_an_independent_model_process():
    pytest.importorskip("torch")
    code = """
from types import SimpleNamespace
import torch
from atlas_runtime.forward_cache import cache_key, forward_identity
model = torch.nn.Linear(2, 2, bias=False).eval()
with torch.no_grad():
    model.weight[:] = torch.tensor([[0.5, -2.0], [0.25, 4.0]])
loaded = SimpleNamespace(model=model, forward_cache_contract={'pure': True, 'revision': 'linear v1'})
identity = forward_identity(loaded, device='cpu')
assert identity is not None
print(cache_key(identity, [1, 2], {'output': [0]}))
"""
    keys = [subprocess.check_output([sys.executable, "-B", "-c", code], text=True, timeout=60).strip()
            for _ in range(2)]
    assert keys[0] == keys[1]


def test_capture_publishes_a_durable_store_object(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from atlas_runtime import capture_taps

    monkeypatch.setattr(capture_taps, "_summaries", lambda *args: {})
    tensor = torch.tensor([[1.0, -0.25]])
    out, store = tmp_path / "capture", tmp_path / "store"
    out.mkdir()
    result = capture_taps._result({"id": "slice", "payload": {"mode": "slice"}}, "observed", 0,
                                  tensor=tensor, out_dir=str(out), store_dir=str(store))
    raw = tensor.numpy().tobytes()
    digest_value = digest(raw)
    assert result["digest"] == digest_value
    assert (out / (digest_value[7:] + ".bin")).read_bytes() == raw
    assert (store / "objects" / digest_value[7:9] / digest_value[7:]).read_bytes() == raw
