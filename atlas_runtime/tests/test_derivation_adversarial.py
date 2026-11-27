from copy import deepcopy
import math

import pytest

from atlas_runtime.derivation_program import compile_program


def test_discovery_does_not_bind_both_comparison_roles_to_the_only_typed_input():
    compare = {"kind": "worker", "operation": "compare", "schema": "comparison", "automatic": True,
               "ports": {name: {"schema": "score"} for name in ("parent", "edited")},
               "version": "1", "fixed": {}, "required": [], "constraints": []}
    operations = {"worker:compare": compare}
    inputs = {"score": {"schema": "score", "value": [1]}}
    study = {"targets": ["comparison"], "inputs": inputs}
    discovery = compile_program({"derive": study}, operations)
    assert discovery["plan"]["unresolved"] == ["comparison"]

    explicit = dict(study, discover=False, methods={"self comparison": {"operation": "worker:compare",
                    "inputs": {"parent": "score", "edited": "score"}}})
    intentional = compile_program({"derive": explicit}, operations)
    assert intentional["plan"]["unresolved"] == []


@pytest.mark.parametrize("use_remainder", [False, True])
def test_partition_odds_keeps_group_cardinality_under_a_large_common_offset(use_remainder):
    torch = pytest.importorskip("torch")
    from atlas_runtime.forward_projections.partition_odds import project

    options = {"groups": {"a": [0]}, "chunk_size": 1}
    if use_remainder:
        options["remainder"] = "b"
    else:
        options["groups"]["b"] = [1, 2]
    values = torch.tensor([[1e20, 1e20, 1e20]], dtype=torch.float64)
    observed = project(values, options)
    assert observed["log_odds"][0][0] == pytest.approx(-math.log(2), abs=1e-12)


def test_compensated_partition_response_keeps_group_mass_after_large_cancellation():
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from atlas_runtime.forward_projections.partition_odds import project
    from atlas_runtime.partition_intervention import law, response

    logits = torch.tensor([[1e20, 0.0, 0.0]], dtype=torch.float64)
    observed = project(logits, {"groups": {"a": [0], "b": [1, 2]}})
    program = {"schema": "atlas.partition_shift/1", "partition_sha256": observed["partition_sha256"],
               "shifts": {"a": -1e20, "b": 0.0}}
    physically_edited = logits + torch.tensor([[-1e20, 0.0, 0.0]], dtype=torch.float64)
    expected = physically_edited.softmax(dim=-1)[0, 0].item()
    assert observed["numeric_payload_bytes"] == 16
    assert response(law(observed), program)["probabilities"][0] == pytest.approx([expected, 1 - expected])


def test_ordinary_vocabulary_projection_retains_only_one_word_per_contrast():
    torch = pytest.importorskip("torch")
    from atlas_runtime.forward_projections.partition_odds import project

    vocabulary = torch.linspace(-3.0, 3.0, 50_257)
    logits = torch.linspace(0.6, 1.4, 24)[:, None] * vocabulary
    projection = project(logits, {"groups": {"a": [0, 2], "b": [1], "c": [30, 40, 100]},
                                  "remainder": "rest"})
    assert projection["row_shape"] == [24]
    assert len(projection["labels"]) == 4
    assert "low_words" not in projection
    assert projection["numeric_payload_bytes"] == 576


def test_shift_cannot_be_replayed_on_modified_law_with_same_claimed_subject():
    pytest.importorskip("scipy")
    from atlas_runtime.partition_intervention import law, response, solve

    original = law({"schema": "atlas.partition_odds/1", "labels": ["a", "b"],
                    "partition_sha256": "partition", "row_shape": [1], "log_odds": [[0.0]]})
    program = solve(original, {"probabilities": {"a": 0.8, "b": 0.2}})
    assert response(original, program)["probabilities"][0] == pytest.approx([0.8, 0.2])
    modified = deepcopy(original)
    modified["log_probabilities"] = [[math.log(0.6), math.log(0.4)]]
    with pytest.raises(ValueError):
        response(modified, program)
