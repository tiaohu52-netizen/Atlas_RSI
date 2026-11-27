from types import SimpleNamespace

import pytest

from atlas_runtime.forward_observe import run_observation


CLAIM = {"pure": True, "revision": "fixture 1", "scope": "CPU evaluation of an explicit token batch",
         "basis": "identity forward with no resident mutation"}


def _loaded():
    torch = pytest.importorskip("torch")

    class Readout(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            return input_ids.to(torch.float32)

    return SimpleNamespace(model=Readout().eval())


def _observe(loaded, root, *, cache=None, **changes):
    return run_observation(loaded, {"input_ids": [2, 5], "max_retained_bytes": 8,
        "cache": {"root": str(root), **(cache or {})}, "consumers": {"exact": {"retain": "bytes"}},
        **changes}, "cpu")


@pytest.mark.parametrize("declaration", [None, {}, {**CLAIM, "pure": False}, {**CLAIM, "revision": " "},
    {**CLAIM, "scope": 4}, {key: value for key, value in CLAIM.items() if key != "basis"},
    {**CLAIM, "backend_identity": float("nan")}])
def test_incomplete_execution_contract_rejected_before_use(tmp_path, declaration):
    with pytest.raises(ValueError, match=r"cache\.execution_contract"):
        _observe(_loaded(), tmp_path, cache={"execution_contract": declaration, "max_bytes": 0})


def test_caller_and_provider_cache_domains_remain_distinct(tmp_path):
    loaded = _loaded()
    loaded.forward_cache_contract = CLAIM
    provider, provider_hot = (_observe(loaded, tmp_path) for _ in range(2))
    assert [one["model_forward_calls"] for one in (provider, provider_hot)] == [1, 0]
    assert provider_hot["cache"]["execution_contract"] == {
        "authority": "provider", "provider": "adapter", "declaration": CLAIM}

    caller, caller_hot = (_observe(loaded, tmp_path, cache={"execution_contract": CLAIM}) for _ in range(2))
    assert [one["model_forward_calls"] for one in (caller, caller_hot)] == [1, 0]
    assert caller_hot["cache"]["execution_contract"] == {"authority": "caller", "declaration": CLAIM}
    assert provider_hot["consumers"]["exact"]["bytes"] == caller_hot["consumers"]["exact"]["bytes"]

    for field in ("revision", "scope", "basis"):
        variant = {**CLAIM, field: CLAIM[field] + " variant"}
        changed = _observe(loaded, tmp_path, cache={"execution_contract": variant})
        assert changed["model_forward_calls"] == 1
        assert changed["cache"]["execution_contract"]["declaration"] == variant
    assert _observe(loaded, tmp_path, cache={"execution_contract": CLAIM})["model_forward_calls"] == 0


def test_caller_cannot_override_negative_provider_training_or_hooks(tmp_path):
    loaded = _loaded()
    config = {"execution_contract": CLAIM}
    assert _observe(loaded, tmp_path, cache=config)["model_forward_calls"] == 1
    assert _observe(loaded, tmp_path, cache=config)["model_forward_calls"] == 0

    def assert_ineligible():
        result = _observe(loaded, tmp_path, cache=config)
        assert result["model_forward_calls"] == 1
        assert result["cache"]["status"] == "ineligible"
        assert "execution_contract" not in result["cache"]

    loaded.model.train()
    assert_ineligible()
    loaded.model.eval()
    hook = loaded.model.register_forward_hook(lambda *args: None)
    try:
        assert_ineligible()
    finally:
        hook.remove()
    loaded.model.atlas_forward_cache_contract = CLAIM
    loaded.forward_cache_contract = {"pure": False, "reason": "external effects"}
    assert_ineligible()


def test_installed_provider_is_discovered_and_its_qualification_is_reported(tmp_path, monkeypatch):
    from atlas_runtime import forward_cache_providers

    loaded = _loaded()

    def prepare(candidate, *, device):
        assert candidate is loaded and device == "cpu"
        return lambda: CLAIM

    def discover(group):
        assert group == "atlas.forward_cache_providers"
        return {"fixture": SimpleNamespace(load=lambda: prepare)}

    monkeypatch.setattr(forward_cache_providers, "installed", discover)
    cold, hot = (_observe(loaded, tmp_path) for _ in range(2))
    assert [one["model_forward_calls"] for one in (cold, hot)] == [1, 0]
    assert hot["cache"]["execution_contract"] == {"authority": "provider", "provider": "installed:fixture",
                                                   "declaration": CLAIM}


def test_workload_seed_keeps_the_default_execution_contract(tmp_path):
    from atlas_runtime.forward_cache_plan import plan_workload

    loaded = _loaded()
    original = tmp_path / "original"
    assert _observe(loaded, original, cache={"execution_contract": CLAIM})["model_forward_calls"] == 1
    result = plan_workload(SimpleNamespace(load=lambda *args: loaded, device="cpu"), {
        "cache": {"root": str(original), "execution_contract": CLAIM}, "seed_root": str(tmp_path / "seed"),
        "queries": [{"id": "exact", "request": {"model": "fixture", "input_ids": [2, 5],
                     "max_retained_bytes": 8, "consumers": {"exact": {"retain": "bytes"}}}}]})
    assert result["selected"]["predicted_forward_calls"] == 0
    assert result["seeded_cache"]["execution_contract"] == CLAIM
    assert _observe(loaded, original, cache=result["seeded_cache"])["model_forward_calls"] == 0
