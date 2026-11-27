from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas_runtime.specimens.polynomial_operators import study_polynomial


def model(inputs, parameters, outputs, constraints=()):
    return {
        "format": "atlas-parametric-polynomial-specimen-v1",
        "inputs": inputs,
        "parameters": parameters,
        "outputs": [
            {
                "name": "y%d" % index,
                "terms": [
                    {
                        "powers": powers,
                        "coefficient": {
                            "terms": [
                                {"powers": parameter_powers, "value": value}
                                for parameter_powers, value in coefficient
                            ]
                        },
                    }
                    for powers, coefficient in terms
                ],
            }
            for index, terms in enumerate(outputs)
        ],
        "domain": {"constraints": list(constraints)},
    }


def coefficient(output, powers):
    return {"coefficient": {"output": output, "powers": powers}}


def derivative(of, variable):
    return {"derivative": {"of": of, "variable": variable}}


def translate(of, variable, by):
    return {"translate": {"of": of, "variable": variable, "by": by}}


def request(source, surrogate, operators, steps, domain=None, **limits):
    return study_polynomial(source, surrogate, domain, operators, steps, **limits)


def values(report, point):
    row = next(row for row in report["result"]["evaluations"] if row["point"] == point)
    return row["values"]


def test_continuous_polynomial_derivative_translation_and_iteration_are_exact():
    source = model(["x"], [], [[
        ([0], [([], 1)]),
        ([1], [([], 2)]),
        ([2], [([], 3)]),
    ]])
    operators = {
        "dx": [derivative({"probe": 0}, "x")],
        "shift": [translate({"probe": 0}, "x", 1)],
    }
    domain = {"constraints": [], "points": [{"x": "2"}, {"x": "-1/2"}]}
    report = request(source, source, operators, ["dx", {"operator": "shift", "repeat": 2}], domain)

    assert report["status"] == "transportable"
    assert [step["admissibility"] for step in report["steps"]] == [
        "ideal_invariant", "ideal_invariant", "ideal_invariant",
    ]
    assert values(report, {"x": "2"}) == ["26"]
    assert values(report, {"x": "-1/2"}) == ["11"]
    assert report["result"]["canonical_polynomial_equal"] is True


def test_constraint_quotient_transports_pointwise_operators_from_distinct_models():
    constraint = {"sub": [{"var": "x"}, {"var": "y"}]}
    source = model(["x", "y"], [], [[([1, 0], [([], 2)]), ([0, 1], [([], 3)])]])
    surrogate = model(["x", "y"], [], [[([1, 0], [([], 5)]), ([0, 1], [([], 0)])]])
    domain = {"constraints": [constraint], "points": [{"x": "2", "y": "2"}]}
    report = request(source, surrogate, {"scale": [{"mul": [{"probe": 0}, {"const": 4}]}]}, ["scale"], domain)

    assert report["status"] == "transportable"
    assert report["domain"]["equivalent"] is True
    assert report["domain"]["normal_form"] == "0"
    assert values(report, {"x": "2", "y": "2"}) == ["40"]
    assert report["result"]["canonical_polynomial_equal"] is True


def test_derivative_that_does_not_preserve_constraint_ideal_is_not_admissible():
    constraint = {"sub": [{"var": "x"}, {"var": "y"}]}
    source = model(["x", "y"], [], [[([1, 0], [([], 1)]), ([0, 1], [([], 1)])]])
    report = request(
        source, source, {"dx": [derivative({"probe": 0}, "x")]}, ["dx"],
        {"constraints": [constraint], "points": [{"x": "1", "y": "1"}]},
    )

    assert report["status"] == "not_admissible"
    witness = report["steps"][0]["witness"]
    assert witness["kind"] == "ideal_not_preserved"
    assert witness["operation"] == "derivative"
    assert witness["variable"] == "x"
    assert witness["constraint_index"] == 0
    assert witness["transformed_constraint"] != "0"


def test_domain_mismatch_has_an_exact_rational_witness():
    source = model(["x"], [], [[([0], [([], 0)]), ([1], [([], 1)])]])
    surrogate = model(["x"], [], [[([0], [([], 1)]), ([1], [([], 1)])]])
    report = request(
        source, surrogate, {"identity": [{"probe": 0}]}, ["identity"],
        {"constraints": [], "points": [{"x": "3/7"}]},
    )

    assert report["status"] == "different"
    assert report["domain"]["witness"] == {
        "point": {"x": "3/7"}, "output": 0, "source": "3/7", "surrogate": "10/7",
    }


def test_parameterized_weight_edit_is_exact_and_repeatable():
    source = model(["x"], ["w"], [[
        ([0], [([1], 1)]),
        ([1], [([1], 2)]),
    ]])
    operators = {
        "shrink": {
            "kind": "coefficient_map",
            "maps": [
                {
                    "output": 0,
                    "powers": [1],
                    "expression": {"mul": [
                        {"sub": [{"const": 1}, {"var": "w"}]},
                        coefficient(0, [1]),
                    ]},
                }
            ],
        }
    }
    domain = {"constraints": [], "points": [{"x": "2", "w": "1/4"}, {"x": "-1", "w": "1/2"}]}
    report = request(source, source, operators, [{"operator": "shrink", "repeat": 2}], domain)

    assert report["status"] == "transportable"
    assert all(step["admissibility"] == "canonical_coefficients" for step in report["steps"])
    assert values(report, {"x": "2", "w": "1/4"}) == ["13/16"]
    assert values(report, {"x": "-1", "w": "1/2"}) == ["1/4"]
    assert report["steps"][0]["edited_coefficients"] == 1


def test_coefficient_map_canonicalizes_equivalent_constraint_representations():
    constraint = {"sub": [{"var": "x"}, {"var": "y"}]}
    source = model(["x", "y"], ["w"], [[
        ([1, 0], [([1], 1)]),
        ([0, 1], [([1], 2)]),
    ]])
    surrogate = model(["x", "y"], ["w"], [[([1, 0], [([1], 3)])]])
    operators = {
        "bias": {
            "kind": "coefficient_map",
            "maps": [{
                "output": 0,
                "powers": [1, 0],
                "expression": {"add": [coefficient(0, [1, 0]), {"const": 1}]},
            }],
        }
    }
    report = request(
        source, surrogate, operators, ["bias"],
        {"constraints": [constraint], "points": [{"x": "2", "y": "2", "w": "3"}]},
    )

    assert report["status"] == "transportable"
    assert values(report, {"x": "2", "y": "2", "w": "3"}) == ["20"]


def test_one_gradient_step_matches_closed_form_and_repeated_training_trajectory():
    source = model(["x"], ["w"], [[([1], [([1], 1)])]])
    operators = {
        "train": {
            "kind": "gradient_step",
            "learning_rate": "1/4",
            "samples": [{"inputs": {"x": "2"}, "targets": ["6"], "weight": "1"}],
        }
    }
    domain = {"constraints": [], "points": [{"x": "2", "w": "1"}, {"x": "2", "w": "5"}]}
    report = request(source, source, operators, [{"operator": "train", "repeat": 2}], domain)

    assert report["status"] == "transportable"
    assert values(report, {"x": "2", "w": "1"}) == ["2"]
    assert values(report, {"x": "2", "w": "5"}) == ["10"]
    assert report["steps"][0]["gradient_parameters"] == ["w"]
    assert report["steps"][0]["loss_terms"] > 0


def test_training_uses_only_measurements_inside_the_equivalence_domain():
    constraint = {"sub": [{"var": "x"}, {"var": "y"}]}
    source = model(["x", "y"], ["w"], [[([1, 0], [([1], 1)])]])
    operators = {
        "train": {
            "kind": "gradient_step",
            "learning_rate": "1/10",
            "samples": [{"inputs": {"x": "1", "y": "2"}, "targets": ["0"]}],
        }
    }
    report = request(
        source, source, operators, ["train"],
        {"constraints": [constraint], "points": [{"x": "1", "y": "1", "w": "1"}]},
    )

    assert report["status"] == "not_admissible"
    assert report["steps"][0]["witness"]["kind"] == "sample_outside_domain"
    assert report["steps"][0]["witness"]["constraint_index"] == 0


def test_uniform_average_integrates_continuous_coordinates_exactly():
    source = model(["x"], ["w"], [[
        ([0], [([1], 1)]),
        ([2], [([0], 1)]),
    ]])
    operators = {
        "mean": [{"average": {
            "of": {"probe": 0},
            "variables": ["x"],
            "bounds": [{"variable": "x", "lower": "-1", "upper": "1"}],
        }}]
    }
    report = request(
        source, source, operators, ["mean"],
        {"constraints": [], "points": [{"x": "7", "w": "2"}]},
    )

    assert report["status"] == "transportable"
    assert values(report, {"x": "7", "w": "2"}) == ["7/3"]


def test_finite_average_is_an_exact_linear_operator():
    source = model(["x"], [], [[([0], [([], 1)]), ([2], [([], 1)])]])
    operators = {
        "mean": [{"average": {
            "of": {"probe": 0},
            "samples": [
                {"values": {"x": "-1"}, "weight": "1"},
                {"values": {"x": "0"}, "weight": "2"},
                {"values": {"x": "1"}, "weight": "1"},
            ],
        }}]
    }
    report = request(source, source, operators, ["mean"], {"constraints": [], "points": [{"x": "9"}]})

    assert report["status"] == "transportable"
    assert values(report, {"x": "9"}) == ["3/2"]


def test_pointwise_operator_reads_the_previous_iteration_result():
    source = model(["x"], [], [[([1], [([], 2)])]])
    operators = {
        "square": [{"mul": [{"probe": 0}, {"probe": 0}]}],
        "dx": [derivative({"probe": 0}, "x")],
    }
    report = request(
        source, source, operators, ["square", "dx"],
        {"constraints": [], "points": [{"x": "3"}]},
    )

    assert report["status"] == "transportable"
    assert values(report, {"x": "3"}) == ["24"]


def test_empty_or_inconsistent_constraint_domain_is_rejected():
    source = model(["x"], [], [[([0], [([], 1)])]])
    inconsistent = model(["x"], [], [[([0], [([], 1)])]], [{"const": 1}])
    with pytest.raises(ValueError, match="constraint ideal is inconsistent"):
        request(inconsistent, inconsistent, {"identity": [{"probe": 0}]}, ["identity"], None)


@pytest.mark.parametrize("limits", [
    {"max_variables": 0},
    {"max_terms": 0},
    {"max_degree": 0},
    {"max_operations": 0},
    {"max_constraints": 0},
    {"max_groebner_basis": 0},
])
def test_polynomial_resource_budgets_fail_closed(limits):
    source = model(["x"], [], [[([0], [([], 1)]), ([2], [([], 1)])]])
    constrained = {"max_constraints", "max_groebner_basis"} & set(limits)
    domain = {"constraints": [{"sub": [{"var": "x"}, {"const": 1}]}] if constrained else []}
    report = request(source, source, {"identity": [{"probe": 0}]}, ["identity"], domain, **limits)

    assert report["status"] == "budget_exceeded"
    assert report["budget"]["limit"] in limits


def test_intermediate_coefficient_growth_is_bounded():
    source = model(["x"], [], [[([0], [([], 4)])]])
    report = request(
        source, source, {"square": [{"mul": [{"probe": 0}, {"probe": 0}]}]}, ["square"],
        {"constraints": []}, max_coefficient_bits=3,
    )

    assert report["status"] == "budget_exceeded"
    assert report["budget"]["limit"] == "max_coefficient_bits"
    assert report["budget"]["actual"] == 5


def test_source_and_surrogate_cannot_move_coordinates_between_inputs_and_parameters():
    source = model(["x"], ["w"], [[([1], [([1], 1)])]])
    surrogate = model(["x", "w"], [], [[([1, 1], [([], 1)])]])
    with pytest.raises(ValueError, match="identical inputs"):
        request(source, surrogate, {"identity": [{"probe": 0}]}, ["identity"], {"constraints": []})


def test_finite_average_checks_intermediate_coefficients_before_zeroing():
    source = model(["x"], [], [[([1], [([], 4)])]])
    operators = {"mean": [{"average": {
        "of": {"probe": 0},
        "samples": [{"values": {"x": "0"}, "weight": "4"}],
    }}]}
    report = request(source, source, operators, ["mean"], {"constraints": []}, max_coefficient_bits=3)

    assert report["status"] == "budget_exceeded"
    assert report["budget"]["limit"] == "max_coefficient_bits"
    assert report["budget"]["actual"] == 5


def test_uniform_average_checks_interval_arithmetic_before_cancellation():
    source = model(["x"], [], [[([0], [([], 1)])]])
    operators = {"mean": [{"average": {
        "of": {"probe": 0}, "variables": ["x"],
        "bounds": [{"variable": "x", "lower": "-4", "upper": "4"}],
    }}]}
    report = request(source, source, operators, ["mean"], {"constraints": []}, max_coefficient_bits=3)

    assert report["status"] == "budget_exceeded"
    assert report["budget"]["limit"] == "max_coefficient_bits"
    assert report["budget"]["actual"] == 4


def test_invalid_operator_and_model_syntax_is_rejected():
    source = model(["x"], [], [[([0], [([], 1)])]])
    with pytest.raises(ValueError, match="unknown expression form"):
        request(source, source, {"bad": [{"eval": "x"}]}, ["bad"], {"constraints": []})
    with pytest.raises(ValueError, match="parameters must be distinct"):
        broken = model(["x"], ["w", "w"], [[([0], [([0], 1)])]])
        request(broken, broken, {"identity": [{"probe": 0}]}, ["identity"], {"constraints": []})


def test_gradient_trains_each_coefficient_by_its_own_partial_derivative():
    source = model(["x"], ["w"], [[
        ([0], [([1], 1)]),
        ([1], [([1], 2)]),
    ]])
    operators = {
        "train": {
            "kind": "gradient_step",
            "learning_rate": "1/10",
            "samples": [{"inputs": {"x": "1"}, "targets": ["5"], "weight": "2"}],
        },
    }
    report = request(
        source, source, operators, ["train"],
        {"constraints": [], "points": [{"x": "1", "w": "1"}, {"x": "2", "w": "1"}]},
    )

    assert report["status"] == "transportable"
    assert values(report, {"x": "1", "w": "1"}) == ["23/5"]
    assert values(report, {"x": "2", "w": "1"}) == ["37/5"]
    row = next(row for row in report["result"]["evaluations"] if row["point"] == {"x": "1", "w": "1"})
    assert row["surrogate_values"] == row["values"]


def test_groebner_normal_form_handles_a_nontrivial_multivariate_ideal():
    constraints = [
        {"sub": [{"mul": [{"var": "x"}, {"var": "y"}]}, {"const": 1}]},
        {"sub": [{"var": "x"}, {"var": "y"}]},
    ]
    source = model(["x", "y"], [], [[([2, 0], [([], 1)])]], constraints)
    surrogate = model(["x", "y"], [], [[([0, 2], [([], 1)])]], constraints)
    report = request(
        source, surrogate, {"identity": [{"probe": 0}]}, ["identity"],
        {"constraints": constraints, "points": [{"x": "1", "y": "1"}, {"x": "-1", "y": "-1"}]},
    )

    assert report["status"] == "transportable"
    assert report["domain"]["groebner_basis_size"] >= 3
    assert report["domain"]["normal_form"] == "0"
    assert values(report, {"x": "1", "y": "1"}) == ["1"]
    assert values(report, {"x": "-1", "y": "-1"}) == ["1"]


def test_finite_average_transports_when_it_preserves_the_constraint_ideal():
    constraints = [{"sub": [{"pow": [{"var": "x"}, 2]}, {"const": 1}]}]
    source = model(["x"], [], [[([2], [([], 1)])]], constraints)
    surrogate = model(["x"], [], [[([0], [([], 1)])]], constraints)
    operators = {"mean": [{"average": {
        "of": {"probe": 0},
        "samples": [{"values": {"x": "-1"}}, {"values": {"x": "1"}}],
    }}]}
    report = request(
        source, surrogate, operators, ["mean"],
        {"constraints": constraints, "points": [{"x": "1"}, {"x": "-1"}]},
    )

    assert report["status"] == "transportable"
    assert values(report, {"x": "1"}) == ["1"]
    assert values(report, {"x": "-1"}) == ["1"]
    assert report["result"]["source"]["outputs"][0]["terms"] == [
        {"powers": [0], "coefficient": "1"},
    ]


def test_uniform_average_reports_the_constraint_it_does_not_preserve():
    constraints = [{"sub": [{"pow": [{"var": "x"}, 2]}, {"const": 1}]}]
    source = model(["x"], [], [[([2], [([], 1)])]], constraints)
    operators = {"mean": [{"average": {
        "of": {"probe": 0}, "variables": ["x"],
        "bounds": [{"variable": "x", "lower": "-1", "upper": "1"}],
    }}]}
    report = request(
        source, source, operators, ["mean"],
        {"constraints": constraints, "points": [{"x": "1"}]},
    )

    assert report["status"] == "not_admissible"
    assert report["steps"][0]["witness"]["kind"] == "ideal_not_preserved"
    assert report["steps"][0]["witness"]["transformed_constraint"] == "-2/3"


def test_float_inputs_use_exact_binary_rational_semantics():
    source = model(["x"], [], [[([0], [([], 0.1)])]])
    report = request(
        source, source, {"identity": [{"probe": 0}]}, ["identity"],
        {"constraints": [], "points": [{"x": "0"}]},
    )

    assert values(report, {"x": "0"}) == [str(Fraction.from_float(0.1))]


def test_worker_discovers_continuous_operator_with_zero_forward(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "python"))
    from worker_protocol import worker_ops
    from worker_op_specimen_polynomial_operator import op_specimen_polynomial_operator

    source = model(["x"], [], [[([1], [([], 1)])]])
    req = {
        "op": "specimen_polynomial_operator",
        "source": source,
        "surrogate": source,
        "domain": {"constraints": [], "points": [{"x": "2"}]},
        "operators": {"dx": [derivative({"probe": 0}, "x")]},
        "steps": ["dx"],
    }
    assert "specimen_polynomial_operator" in worker_ops()
    response = op_specimen_polynomial_operator(None, req)
    assert response[0]["done"]["n_forward"] == 0
    assert response[0]["done"]["output"]["value"]["status"] == "transportable"


@pytest.mark.parametrize("status", ["different", "not_admissible", "budget_exceeded"])
def test_worker_failure_is_error_and_forces_nonzero_exit(status, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "python"))
    from worker_op_specimen_polynomial_operator import op_specimen_polynomial_operator

    source = model(["x", "y"], [], [[([1, 0], [([], 1)]), ([0, 1], [([], 1)])]])
    surrogate = model(["x", "y"], [], [[([1, 0], [([], 1)]), ([0, 1], [([], 2)])]])
    req = {
        "op": "specimen_polynomial_operator",
        "source": source,
        "surrogate": surrogate,
        "domain": {"constraints": [], "points": [{"x": "1", "y": "1"}]},
        "operators": {"identity": [{"probe": 0}]},
        "steps": ["identity"],
    }
    if status == "not_admissible":
        req["surrogate"] = source
        req["domain"]["constraints"] = [{"sub": [{"var": "x"}, {"var": "y"}]}]
        req["operators"] = {"dx": [derivative({"probe": 0}, "x")]}
        req["steps"] = ["dx"]
    elif status == "budget_exceeded":
        req["limits"] = {"max_steps": 0}
    worker = SimpleNamespace(exit_code=0)

    response = op_specimen_polynomial_operator(worker, req)

    assert "error" in response[0] and "done" not in response[0]
    assert response[0]["error"]["type"] == "PolynomialOperatorStudyFailure"
    assert response[0]["error"]["report"]["status"] == status
    assert worker.exit_code == 1


def test_worker_success_resets_a_prior_request_failure(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "python"))
    from worker_op_specimen_polynomial_operator import op_specimen_polynomial_operator

    source = model(["x"], [], [[([1], [([], 1)])]])
    surrogate = model(["x"], [], [[([1], [([], 2)])]])
    req = {
        "op": "specimen_polynomial_operator",
        "source": source,
        "surrogate": surrogate,
        "domain": {"constraints": [], "points": [{"x": "2"}]},
        "operators": {"identity": [{"probe": 0}]},
        "steps": ["identity"],
    }
    worker = SimpleNamespace(exit_code=0)
    assert "error" in op_specimen_polynomial_operator(worker, req)[0]
    assert worker.exit_code == 1

    req["surrogate"] = source
    response = op_specimen_polynomial_operator(worker, req)

    assert response[0]["done"]["output"]["value"]["status"] == "transportable"
    assert worker.exit_code == 0
