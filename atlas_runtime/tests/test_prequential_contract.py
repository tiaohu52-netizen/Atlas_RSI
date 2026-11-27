from types import SimpleNamespace

import pytest

from atlas_runtime.loss_panel import PANEL_SCHEMA
from atlas_runtime.prequential import REPORT_SCHEMA
from python.atlas_worker import Worker


def test_archived_expert_panel_and_legacy_array_fold_the_same_events():
    worker = Worker(SimpleNamespace(device="cpu"))
    losses = [{"cold": 1.0, "warm": 2.0}, {"cold": 3.0, "warm": 0.125}]
    legacy = worker.handle({"op": "prequential", "events": losses})[-1]["done"]
    panel = {"schema": PANEL_SCHEMA, "observations": [
        {"document": "z", "losses": losses[0]},
        {"document": "a", "losses": losses[1]},
    ]}
    request = {"op": "prequential", "events": panel, "output_contract": REPORT_SCHEMA}
    result = worker.handle(request)[-1]["done"]
    assert result["n_forward"] == 0
    assert legacy["output"]["schema"] == "application/json"
    assert result["output"]["schema"] == REPORT_SCHEMA
    assert result["output"]["value"] == legacy["output"]["value"]
    reversed_result = worker.handle(dict(request, events=dict(
        panel, observations=panel["observations"][::-1],
    )))[-1]["done"]["output"]["value"]
    assert reversed_result["next_token_nll"] != result["output"]["value"]["next_token_nll"]
    assert reversed_result["state"]["mixed_nll"] == pytest.approx(result["output"]["value"]["state"]["mixed_nll"])
    with pytest.raises(ValueError, match="observation 0"):
        worker.handle(dict(request, events={"schema": PANEL_SCHEMA, "observations": [
            {"losses": {"cold": True, "warm": 1.0}},
        ]}))
    with pytest.raises(ValueError, match="same expert set"):
        worker.handle(dict(request, events={"schema": PANEL_SCHEMA, "observations": [
            {"losses": losses[0]}, {"losses": {"other": 1.0}},
        ]}))
