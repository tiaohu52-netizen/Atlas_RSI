import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atlas_runtime import extensions, paths
from atlas_runtime.adapters import registry
from atlas_runtime.adapters.base import Loaded, ModelAdapter
from atlas_runtime.loop_graph_candidates import proposals
from atlas_runtime.loop_graph_declared import region_layout
from atlas_runtime.loop_graph_profile import implementation_digest
from atlas_runtime.loop_kernel import activate_profile
from atlas_runtime.loop_layout import loop_plans
from atlas_runtime.loop_module_profile import profile_checkpoint
from atlas_runtime.loop_operator_registry import Operator
from atlas_runtime.model_identity import state_sha256


class LabModel(ModelAdapter):
    name = "laboratory"
    kinds = ("lab-model:",)

    def load(self, spec, device, **kwargs):
        return Loaded(torch.nn.Identity().to(device))


@contextmanager
def count_calls(loaded, plans, recipe, active):
    assert plans is None
    calls = Counter()
    hook = loaded.model.register_forward_pre_hook(
        lambda *args: calls.update(["observed"])
    )
    try:
        yield {"calls": calls, "bound_modules": 1}
    finally:
        hook.remove()


def implementation(recipe):
    import hashlib

    return {
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    }


observer = Operator(implementation, count_calls)


def test_data_discovery_stays_inside_selected_roots(tmp_path, monkeypatch):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    data = tmp_path / "shared"
    for name in ("handover_a", "handover_b"):
        (data / name / "ref" / "models").mkdir(parents=True)
    monkeypatch.setattr(paths, "project_root", lambda: workspace)
    monkeypatch.setattr(paths, "_bundled_root", lambda: None)
    monkeypatch.delenv("ATLAS_DATA_ROOTS", raising=False)
    monkeypatch.delenv("ATLAS_HANDOVER_ROOT", raising=False)
    paths.handover_root.cache_clear()
    try:
        assert paths.data_roots() == [workspace]
        with pytest.raises(paths.MissingArtifact):
            paths.handover_root()
        monkeypatch.setenv("ATLAS_DATA_ROOTS", str(data))
        with pytest.raises(paths.MissingArtifact, match="多个"):
            paths.handover_root()
        monkeypatch.setenv("ATLAS_HANDOVER_ROOT", str(data / "handover_b"))
        assert paths.handover_root() == data / "handover_b"
    finally:
        paths.handover_root.cache_clear()


def test_observing_a_model_uses_the_requested_input_and_executable(
    tmp_path, monkeypatch
):
    from atlas_runtime.commands.run_plan import make_inputs
    from atlas_runtime.device import resolve_device

    native = tmp_path / "my atlas"
    monkeypatch.setenv("ATLAS_BIN", str(native))
    assert Path(paths.native_executable()) == native
    monkeypatch.delenv("ATLAS_BIN", raising=False)
    monkeypatch.setattr(paths, "project_root", lambda: tmp_path / "repo")
    monkeypatch.setattr(paths, "_bundled_root", lambda: None)
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    import os
    protected_name = "atlas.exe" if os.name == "nt" else "atlas"
    protected_bin = tmp_path / "repo" / ".atlas-bin" / protected_name
    protected_bin.parent.mkdir(parents=True)
    protected_bin.write_bytes(b"stub")
    assert Path(paths.native_executable()) == protected_bin.resolve()
    monkeypatch.setenv("ATLAS_DEVICE", "cpu")
    assert resolve_device() == "cpu"
    assert resolve_device("cuda:3") == "cuda:3"
    assert make_inputs(None, None, 1, 2, input_ids=[[7, 8, 9]]) == (
        [[7, 8]],
        "request.input_ids",
    )
    with pytest.raises(ValueError, match="provide input_ids"):
        make_inputs(lambda _: {"input_ids": [0]}, None, 1, 0)


def test_installed_adapter_and_operator_load_on_cpu_and_release(tmp_path, monkeypatch):
    package = tmp_path / "atlas_local_test-1.dist-info"
    package.mkdir()
    (package / "METADATA").write_text(
        "Name: atlas-local-test\nVersion: 1\n", encoding="utf8"
    )
    (package / "entry_points.txt").write_text(
        f"[atlas.model_adapters]\nlaboratory = {__name__}:LabModel\n"
        f"[atlas.loop_operators]\nrecord_visits = {__name__}:observer\n",
        encoding="utf8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    registry.reset()
    extensions.installed.cache_clear()
    try:
        loaded = registry.load("lab-model:any", device="cpu")
        recipe = {"implementation": "record_visits"}
        cert = {
            "accepted": True,
            "recipe": recipe,
            "requires": {"device_type": "cpu"},
            "evidence_sha256": "test",
            "provenance": implementation(recipe),
        }
        profile = {
            "format": "atlas-loop-execution-v2",
            "certificates": [cert],
            "weight_digest": state_sha256(loaded.model, 32),
            "fingerprint_chunk_bytes": 32,
        }
        path = tmp_path / "profile.json"
        path.write_text(json.dumps(profile), encoding="utf8")
        activate_profile(loaded, path, "cpu")
        result = loaded.meta["loop_execution"]
        assert result["status"] == "active"
        assert loaded.model(torch.tensor(4)).item() == 4
        assert result["calls"] == {"observed": 1}
        loaded.close()
        loaded.model(torch.tensor(5))
        assert result["calls"] == {"observed": 1}
        cert["requires"]["device_type"] = "cuda"
        path.write_text(json.dumps(profile), encoding="utf8")
        activate_profile(loaded, path, "cpu")
        assert "device_type" in loaded.meta["loop_execution"]["reason"]
    finally:
        registry.reset()
        extensions.installed.cache_clear()


class RenamedDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.unfamiliar = torch.nn.Identity()

    def forward(self, input_ids, past_key_values, **kwargs):
        visits = past_key_values.get_seq_length() if past_key_values else 0
        token = self.unfamiliar(input_ids)
        logits = torch.nn.functional.one_hot(token, 3).float()
        return SimpleNamespace(
            logits=logits,
            past_key_values=SimpleNamespace(
                get_seq_length=lambda: visits + token.shape[1]
            ),
        )


def test_live_cpu_intervals_use_actual_paths_and_budget_limits_subsets():
    model = RenamedDecoder().eval()
    worker = SimpleNamespace(
        device="cpu", load=lambda spec: Loaded(model), unload=lambda spec: None
    )
    raw = {
        "model": "fixture",
        "fingerprint_chunk_bytes": 32,
        "weight_digest": state_sha256(model, 32),
        "reference_corpus": {"sha256": "fixture"},
    }
    cases = [
        dict(
            id=str(i),
            unit=str(i),
            panel="p",
            group="g",
            prefix_ids=[1],
            target_ids=[1, 2, 1, 0],
        )
        for i in range(2)
    ]
    protocol = dict(
        decode_warmup=1,
        decode_steps=2,
        maximum_prefix_tokens=1,
        pairs_per_stratum=1,
        seed="x",
    )
    report = profile_checkpoint(worker, raw, cases, protocol)
    measured = report["evidence"]["module_intervals"]
    assert (
        report["resources"]["model_forwards"]
        == report["resources"]["decoder_forwards"]
        > 0
    )
    assert "root_forwards" not in report["resources"]
    assert measured["unfamiliar"]["calls_per_token"] == 1
    assert measured["unfamiliar"]["milliseconds_per_token"] > 0
    assert report["evidence"]["rows"][0]["full_logits_equal"]
    layout = region_layout(model, {"unfamiliar": {"group": "ordinary.name"}})
    options, info = proposals(model, None, layout, report, {})
    assert list(options.values()) == [["ordinary.name"]]
    assert (
        info["attributed_ms_per_token"]["ordinary.name"]
        == measured["unfamiliar"]["milliseconds_per_token"]
    )
    many = {f"blocks.{i}": (f"family{i}", None) for i in range(40)}
    options, info = proposals(model, None, many, report, {"candidate_budget": 42})
    assert len(options) == 42 and info["available_subsets"] == 2**40 - 1
    model.atlas_loop_plans = lambda: "model-owned plan"
    assert loop_plans(model) == "model-owned plan"
    model.unfamiliar.alias = torch.nn.Identity()
    with pytest.raises(ValueError, match="overlapping"):
        region_layout(
            model, {"unfamiliar": {"group": "a"}, "unfamiliar.alias": {"group": "b"}}
        )
    assert implementation_digest(layout) != implementation_digest()
