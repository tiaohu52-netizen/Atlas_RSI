from types import SimpleNamespace

import pytest

from atlas_runtime.forward_observe import run_observation


def _loaded():
    torch = pytest.importorskip("torch")

    class Readout(torch.nn.Module):
        def forward(self, input_ids):
            return input_ids.to(torch.float64)

    return SimpleNamespace(model=Readout().eval(),
                           forward_cache_contract={"pure": True, "revision": "projection budget specimen v1"})


def _projection(index):
    return {"project": {"name": "partition_odds", "options": {
        "groups": {"picked": [index]}, "remainder": "rest"}}, "summary": ["shape"]}


def _observe(loaded, storage, consumers, max_bytes):
    return run_observation(loaded, {"input_ids": [1, 2, 3], "cache": {"root": str(storage)},
                                    "consumers": consumers, "max_projection_bytes": max_bytes}, "cpu")


def _declined(row):
    return (row["status"] == "partial" and "projection" not in row
            and row["projection_status"]["status"] == "budget_exceeded"
            and row["summary"]["shape"]["value"] == [1, 3])


def test_shared_projection_charged_once_cold_and_warm_and_omitted_by_smaller_budget(tmp_path):
    loaded = _loaded()
    consumers = {name: _projection(0) for name in ("one", "alias")}
    cold = _observe(loaded, tmp_path, consumers, 8)
    assert (cold["model_forward_calls"], cold["projection_calls"], cold["projected_payload_bytes"]) == (1, 1, 8)
    original = cold["consumers"]["one"]["projection"]
    assert cold["consumers"]["alias"]["projection"] == original
    assert cold["retained_tensor_bytes"] == 0

    hot = _observe(loaded, tmp_path, consumers, 8)
    assert (hot["model_forward_calls"], hot["projection_calls"], hot["projected_payload_bytes"]) == (0, 0, 8)
    assert all(row["projection"] == original and row["projection_origin"] == "cache"
               for row in hot["consumers"].values())

    limited = _observe(loaded, tmp_path, consumers, 7)
    assert (limited["model_forward_calls"], limited["projection_calls"], limited["projected_payload_bytes"]) == (0, 0, 0)
    assert limited["max_projection_bytes"] == 7
    assert all(_declined(row) for row in limited["consumers"].values())
    recovered = _observe(loaded, tmp_path, consumers, 8)
    assert recovered["model_forward_calls"] == 0
    assert recovered["consumers"]["one"]["projection"] == original


def test_cold_declined_projection_does_not_leave_a_reusable_value(tmp_path):
    loaded = _loaded()
    consumers = {"out": _projection(0)}
    declined = _observe(loaded, tmp_path, consumers, 0)
    assert (declined["model_forward_calls"], declined["projected_payload_bytes"]) == (1, 0)
    assert _declined(declined["consumers"]["out"])
    allowed = _observe(loaded, tmp_path, consumers, 8)
    assert (allowed["model_forward_calls"], allowed["projected_payload_bytes"]) == (1, 8)
    assert allowed["consumers"]["out"]["projection_origin"] == "forward"


def test_partial_cache_hit_preserves_request_order_for_projection_budget(tmp_path):
    loaded = _loaded()
    consumers = {"first": _projection(0), "second": _projection(1)}
    cold = _observe(loaded, tmp_path / "cold", consumers, 8)
    assert list(cold["consumers"]) == ["first", "second"]
    assert cold["consumers"]["first"]["status"] == "observed"
    assert _declined(cold["consumers"]["second"])

    root = tmp_path / "preheated"
    seed = _observe(loaded, root, {"second": consumers["second"]}, 8)
    assert seed["consumers"]["second"]["status"] == "observed"
    mixed = _observe(loaded, root, consumers, 8)
    assert (mixed["model_forward_calls"], mixed["projection_calls"], mixed["projected_payload_bytes"]) == (1, 1, 8)
    assert mixed["consumers"]["first"]["projection"] == cold["consumers"]["first"]["projection"]
    assert _declined(mixed["consumers"]["second"])

    warmed = _observe(loaded, root, consumers, 16)
    assert (warmed["model_forward_calls"], warmed["projection_calls"], warmed["projected_payload_bytes"]) == (0, 0, 16)
    assert all(row["projection_origin"] == "cache" for row in warmed["consumers"].values())
