"""Dynamic event trace validation: exactness, tamper-evidence, opaque-engine honesty."""
from fractions import Fraction

import pytest

from atlas_runtime.specimens.dynamic_events import EventTrace, instrumented_train_round
from atlas_runtime.specimens.edit_undo_cache import OneParameterModel


def test_train_round_events_reconstruct_computation():
    trace = EventTrace()
    model = OneParameterModel(theta=Fraction(1))
    post = instrumented_train_round(trace, model, [(Fraction(2), Fraction(4))], lr=Fraction(1, 10))
    # exact arithmetic: prediction 2, target 4 — gradient 2·(2-4)·2/1 = -8; theta := 1 + 8/10
    assert post["gradient"] == Fraction(-8)
    assert model.theta == Fraction(9, 5)
    # trace carries both endpoints — the round is reconstructible
    pre = trace.events[0]["payload"]
    assert pre["theta"] == Fraction(1)
    assert trace.events[1]["payload"]["theta"] == Fraction(9, 5)


def test_chain_verification_positive():
    trace = EventTrace()
    model = OneParameterModel(theta=Fraction(1))
    instrumented_train_round(trace, model, [(Fraction(1), Fraction(1))], lr=Fraction(1, 2))
    assert trace.verify_chain()["valid"] is True


def test_tamper_detection_negative_control():
    """The chain must bite: editing a historical payload breaks verification."""
    trace = EventTrace()
    trace.emit("internal", "forward", {"out": Fraction(3)})
    trace.emit("internal", "forward", {"out": Fraction(4)})
    trace.events[0]["payload"]["out"] = Fraction(999)  # tamper
    result = trace.verify_chain()
    assert result["valid"] is False
    assert result["position"] == 0


def test_reorder_detection():
    trace = EventTrace()
    trace.emit("internal", "forward", {"out": Fraction(1)})
    trace.emit("internal", "forward", {"out": Fraction(2)})
    trace.events[0], trace.events[1] = trace.events[1], trace.events[0]  # reorder
    assert trace.verify_chain()["valid"] is False


def test_boundary_events_type_separated():
    """Opaque-engine honesty: boundary events exist but are type-marked — the substrate
    prevents them from masquerading as internal measurements."""
    trace = EventTrace()
    trace.emit("boundary", "forward", {"note": "opaque engine request/response only"})
    assert trace.events[0]["kind"] == "boundary"
    assert trace.verify_chain()["valid"] is True  # chain still integrity-protects boundary events
