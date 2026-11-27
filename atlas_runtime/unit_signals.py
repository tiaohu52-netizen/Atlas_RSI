"""Build `atlas.unit_evaluate_request/1` from measured capture results.

This module is a pure adapter between the capture executor and `unit.evaluate`.
It never loads a model and never invents a value: a capture result that is not
`observed`, or a missing summary, is rejected with an explicit error.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional
from .contract.generated import schema_id

SCHEMA_UNIT_EVALUATE_REQUEST = schema_id("unit_evaluate_request")
SCHEMA_CAPTURE_RESULT = schema_id("capture_result")


def observation_for(unit: Mapping[str, Any], estimator: str = "mean") -> Dict[str, Any]:
    """Return the observation functional declared by a unit."""
    return {
        "quantity": str(unit["observation_quantity"]),
        "unit": str(unit["observation_unit"]),
        "estimator": estimator,
    }


def signal_from_capture(
    result: Mapping[str, Any],
    unit: str,
    *,
    estimator: str = "mean",
    summary_key: str = "mean",
) -> Dict[str, Any]:
    """Extract one signal from an observed capture result.

    The capture result is not silently treated as a number: status, summary and
    provenance are all preserved. Missing/error results raise ValueError.
    """
    if result.get("schema") != SCHEMA_CAPTURE_RESULT:
        raise ValueError("capture result schema 必须是 %s" % SCHEMA_CAPTURE_RESULT)
    status = result.get("status")
    if status != "observed":
        raise ValueError("capture result status=%r；不能当作 signal" % (status,))
    summary = result.get("summary") or {}
    if summary_key not in summary:
        raise ValueError("capture result 缺 summary.%s" % summary_key)
    value = float(summary[summary_key])
    return {
        "value": value,
        "unit": unit,
        "estimator": estimator,
        "provenance": {
            "source": SCHEMA_CAPTURE_RESULT,
            "tap": result.get("tap"),
            "sequence": result.get("sequence"),
            "frame": result.get("frame"),
            "summary": summary_key,
        },
    }


def build_evaluate_request(
    unit: Mapping[str, Any],
    signals: Mapping[str, Mapping[str, Any]],
    baseline: Optional[Mapping[str, Mapping[str, Any]]] = None,
    *,
    estimator: str = "mean",
) -> Dict[str, Any]:
    """Build a unit evaluation request without mutating the inputs."""
    request: Dict[str, Any] = {
        "schema": SCHEMA_UNIT_EVALUATE_REQUEST,
        "unit": dict(unit),
        "observation_fn": observation_for(unit, estimator),
        "signals": {key: dict(value) for key, value in signals.items()},
    }
    if baseline is not None:
        request["baseline"] = {key: dict(value) for key, value in baseline.items()}
    return request
