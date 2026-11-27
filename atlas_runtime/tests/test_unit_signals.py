"""Unit signal adapter: capture stays measured and missing stays missing."""

from __future__ import annotations

import pytest

from atlas_runtime.unit_signals import (
    build_evaluate_request,
    observation_for,
    signal_from_capture,
)


def capture_result(**overrides):
    result = {
        "schema": "atlas.capture.result/1",
        "tap": "o0",
        "status": "observed",
        "summary": {"mean": 0.5, "norm": 1.5},
        "frame": "output",
        "sequence": 0,
    }
    result.update(overrides)
    return result


def unit():
    return {
        "schema": "atlas.unit/1",
        "id": "u1",
        "kind": "function",
        "region": ["o0"],
        "observation_quantity": "activation.mean",
        "observation_unit": "dimensionless",
    }


def test_observation_matches_unit_declaration():
    assert observation_for(unit()) == {
        "quantity": "activation.mean",
        "unit": "dimensionless",
        "estimator": "mean",
    }


def test_signal_from_capture_preserves_provenance():
    signal = signal_from_capture(capture_result(), "dimensionless")
    assert signal["value"] == 0.5
    assert signal["unit"] == "dimensionless"
    assert signal["provenance"]["tap"] == "o0"
    assert signal["provenance"]["summary"] == "mean"


def test_signal_rejects_non_observed_and_missing_summary():
    with pytest.raises(ValueError, match="status"):
        signal_from_capture(capture_result(status="missing"), "dimensionless")
    with pytest.raises(ValueError, match="summary"):
        signal_from_capture(capture_result(summary={}), "dimensionless")


def test_build_request_does_not_mutate_inputs():
    item = unit()
    signal = signal_from_capture(capture_result(), "dimensionless")
    request = build_evaluate_request(item, {"o0": signal}, {"o0": signal})
    assert request["schema"] == "atlas.unit_evaluate_request/1"
    assert request["observation_fn"]["quantity"] == "activation.mean"
    assert request["signals"]["o0"]["value"] == 0.5
    assert request["baseline"]["o0"]["value"] == 0.5
    assert item["region"] == ["o0"]
