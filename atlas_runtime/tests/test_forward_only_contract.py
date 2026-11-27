"""Forward-only specimen capability contract: honest routing, negative controls."""
import pytest

from atlas_runtime.specimens.operator_contract import (
    CAPABILITIES, FORWARD_ONLY_FORMAT, capability_matrix, check_operation, route,
)


def test_forward_only_admits_evaluation_only():
    assert check_operation(FORWARD_ONLY_FORMAT, "evaluation") is None
    assert capability_matrix(FORWARD_ONLY_FORMAT) == ["evaluation"]


def test_structural_operations_refused_with_named_missing_structure():
    for op in ("oracle_minimal_language", "symbolic_training", "operator_transport"):
        reason = check_operation(FORWARD_ONLY_FORMAT, op)
        assert reason is not None
        assert "algebraic structure" in reason or "specimen structure" in reason
        assert op in reason  # the refusal names what was refused


def test_structured_formats_retain_full_capabilities():
    for fmt, must_have in (
        ("atlas-multilinear-specimen-v1", {"oracle_minimal_language", "symbolic_training"}),
        ("atlas-parametric-polynomial-specimen-v1", {"operator_transport"}),
    ):
        caps = capability_matrix(fmt)
        assert must_have <= set(caps), (fmt, caps)
        for op in must_have:
            assert check_operation(fmt, op) is None


def test_unknown_format_refused_not_guessed():
    reason = check_operation("atlas-made-up-format-v9", "evaluation")
    assert reason is not None and "unknown format" in reason
    assert capability_matrix("atlas-made-up-format-v9") == []
    with pytest.raises(ValueError):
        route(FORWARD_ONLY_FORMAT)  # forward-only has no exact engine — routing must refuse
