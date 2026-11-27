from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas_runtime.specimens.operators import study


def specimen(terms):
    return {
        "format": "atlas-multilinear-specimen-v1",
        "axes": ["x", "y"],
        "terms": [{"axes": axes, "coefficient": values} for axes, values in terms],
        "readout": {"leaves": []},
        "reference": {"active": []},
    }


def probe(axes, output=0):
    return {"probe": {"mask": axes, "output": output}}


def request(source, surrogate, domain, operators, steps, **limits):
    return study(source, surrogate, domain, operators, steps, **limits)


def test_safe_operator_transports_exactly_from_declared_domain():
    source = specimen([([], [0, 0]), (["x"], [1, 2]), (["y"], [3, 4]), (["x", "y"], [5, 6])])
    surrogate = specimen([([], [0, 0]), (["x"], [1, 2]), (["y"], [3, 4]), (["x", "y"], [7, 8])])
    operators = {"mix": [
        {"add": [probe([], 0), probe(["x"], 0)]},
        {"sub": [probe([], 1), probe(["x"], 1)]},
    ]}
    report = request(source, surrogate, [[], ["x"]], operators, ["mix"])

    assert report["status"] == "transportable"
    assert report["domain"]["equivalent"] is True
    assert report["steps"][0]["required_inputs"] == [
        {"mask": [], "output": 0}, {"mask": [], "output": 1},
        {"mask": ["x"], "output": 0}, {"mask": ["x"], "output": 1},
    ]
    assert report["steps"][0]["missing_edges"] == []
    assert report["result"]["equal"] is True
    assert report["result"]["full_table_equal"] is False
    row = report["result"]["source"]["rows"][3]
    assert row == {"mask": ["x", "y"], "values": ["12", "8"]}
    assert report["result"]["surrogate"]["rows"][3] == {"mask": ["x", "y"], "values": ["14", "10"]}
    for mask in ([], ["x"]):
        index = 0 if not mask else 1
        assert report["result"]["source"]["rows"][index] == report["result"]["surrogate"]["rows"][index]


def test_domain_vanishing_factor_removes_an_outside_dependency():
    source = specimen([([], [1]), (["x"], [2]), (["y"], [3]), (["x", "y"], [4])])
    surrogate = specimen([([], [1]), (["x"], [5]), (["y"], [6]), (["x", "y"], [7])])
    operators = {
        "vanish": [{"mul": [
            {"sub": [probe([]), {"const": 1}]},
            probe(["y"]),
        ]}],
    }
    report = request(source, surrogate, [[]], operators, ["vanish"])

    assert report["status"] == "transportable"
    assert report["steps"][0]["required_inputs"] == [{"mask": [], "output": 0}]
    assert report["steps"][0]["missing_edges"] == []
    assert report["result"]["equal"] is True
    assert report["result"]["full_table_equal"] is False
    assert report["result"]["source"]["rows"][0] == {"mask": [], "values": ["0"]}
    assert report["result"]["surrogate"]["rows"][0] == {"mask": [], "values": ["0"]}


def test_domain_substitution_preserves_real_outside_dependency():
    source = specimen([([], [2]), (["x"], [3]), (["y"], [5]), (["x", "y"], [7])])
    surrogate = specimen([([], [2]), (["x"], [11]), (["y"], [13]), (["x", "y"], [17])])
    operators = {"scaled_y": [{"mul": [probe([]), probe(["y"])]}]}
    report = request(source, surrogate, [[]], operators, ["scaled_y"])

    assert report["status"] == "not_admissible"
    witness = report["steps"][0]["witness"]
    assert witness["coefficient"] == "2"
    assert witness["outside_probe"] == {"mask": ["y"], "output": 0}
    assert witness["substituted_inputs"] == [
        {"probe": {"mask": [], "output": 0}, "value": "2"},
    ]


def test_empty_domain_is_rejected_instead_of_vacuous_transport():
    source = specimen([([], [0]), (["x"], [1]), (["y"], [0]), (["x", "y"], [0])])
    surrogate = specimen([([], [1]), (["x"], [2]), (["y"], [3]), (["x", "y"], [4])])
    with pytest.raises(ValueError, match="domain must declare at least one measurement edge"):
        request(source, surrogate, [], {"identity": [probe([])]}, ["identity"])


def test_outside_domain_dependency_is_not_admissible_and_has_symbolic_witness():
    source = specimen([([], [0, 0]), (["x"], [1, 2]), (["y"], [3, 4]), (["x", "y"], [5, 6])])
    surrogate = specimen([([], [0, 0]), (["x"], [1, 2]), (["y"], [3, 4]), (["x", "y"], [7, 8])])
    operators = {"read_y": [probe(["y"]), {"const": 0}]}
    report = request(source, surrogate, [[]], operators, ["read_y"])

    assert report["status"] == "not_admissible"
    assert report["steps"][0]["missing_edges"] == [{"mask": ["y"], "output": 0}]
    witness = report["steps"][0]["witness"]
    assert witness["outside_probe"] == {"mask": ["y"], "output": 0}
    assert witness["output"] == 0
    assert Fraction(witness["coefficient"]) != 0
    assert report["result"] is None


def test_symbolic_cancellation_removes_fake_dependencies():
    source = specimen([([], [0, 0]), (["x"], [1, 0]), (["y"], [2, 0]), (["x", "y"], [3, 0])])
    surrogate = specimen([([], [0, 0]), (["x"], [4, 0]), (["y"], [5, 0]), (["x", "y"], [6, 0])])
    operators = {"cancel": [
        {"sub": [probe(["x"]), probe(["x"])]},
        {"sub": [
            {"mul": [probe(["x"]), probe(["y"])]},
            {"mul": [probe(["y"]), probe(["x"])]},
        ]},
    ]}
    report = request(source, surrogate, [[]], operators, ["cancel"])

    assert report["status"] == "transportable"
    assert report["steps"][0]["missing_edges"] == []
    assert all(row["values"] == ["0", "0"] for row in report["result"]["source"]["rows"])


def test_undeclared_output_at_a_measured_mask_is_still_a_missing_edge():
    source = specimen([([], [0, 1]), (["x"], [0, 0]), (["y"], [1, 2]), (["x", "y"], [0, 0])])
    surrogate = specimen([([], [0, 1]), (["x"], [0, 0]), (["y"], [1, 3]), (["x", "y"], [0, 0])])
    operators = {"derived": [probe(["y"], 1), probe([], 1)]}
    report = request(source, surrogate, [[], {"mask": ["y"], "outputs": [0]}], operators, ["derived"])

    assert report["status"] == "not_admissible"
    assert report["steps"][0]["missing_edges"] == [{"mask": ["y"], "output": 1}]
    assert report["steps"][0]["witness"]["outside_probe"] == {"mask": ["y"], "output": 1}


def test_finite_difference_transports_on_a_declared_subcube():
    source = specimen([([], [1]), (["x"], [3]), (["y"], [10]), (["x", "y"], [20])])
    surrogate = specimen([([], [1]), (["x"], [3]), (["y"], [11]), (["x", "y"], [30])])
    operators = {"dx": [{"sub": [probe(["x"]), probe([])]}]}
    report = request(source, surrogate, [[], ["x"]], operators, ["dx"])

    assert report["status"] == "transportable"
    assert report["result"]["equal"] is True
    assert [row["values"] for row in report["result"]["source"]["rows"][:2]] == [["3"], ["-3"]]
    assert [row["values"] for row in report["result"]["surrogate"]["rows"][:2]] == [["3"], ["-3"]]
    assert report["result"]["full_table_equal"] is False


def test_operator_iteration_composes_on_the_transformed_surface():
    source = specimen([([], [2]), (["x"], [1]), (["y"], [0]), (["x", "y"], [0])])
    operators = {
        "shift": [{"add": [probe([], 0), {"const": 1}]}],
        "square": [{"mul": [probe([], 0), probe([], 0)]}],
    }
    report = request(source, source, [[], ["x"], ["y"], ["x", "y"]], operators,
                     [{"operator": "shift", "repeat": 2}, "square"])

    assert report["status"] == "transportable"
    assert [step["iteration"] for step in report["steps"]] == [1, 2, 1]
    assert report["result"]["source"]["rows"][0] == {"mask": [], "values": ["16"]}
    assert report["result"]["source"]["rows"][1] == {"mask": ["x"], "values": ["25"]}


def test_domain_mismatch_stops_before_running_operator():
    source = specimen([([], [0]), (["x"], [1]), (["y"], [0]), (["x", "y"], [0])])
    surrogate = specimen([([], [1]), (["x"], [1]), (["y"], [0]), (["x", "y"], [0])])
    report = request(source, surrogate, [[]], {"identity": [probe([], 0)]}, ["identity"])

    assert report["status"] == "different"
    assert report["domain"]["equivalent"] is False
    assert report["domain"]["witness"] == {
        "mask": [], "output": 0, "source": "0", "surrogate": "1",
    }
    assert report["steps"] == []


@pytest.mark.parametrize("limits", [{"max_points": 3}, {"max_terms": 0}, {"max_degree": 0}])
def test_explicit_budgets_fail_closed(limits):
    source = specimen([([], [0]), (["x"], [1]), (["y"], [0]), (["x", "y"], [0])])
    report = request(source, source, [[]], {"identity": [probe([], 0)]}, ["identity"], **limits)

    assert report["status"] == "budget_exceeded"
    assert report["budget"]["limit"] in limits
    assert report["steps"] == []


@pytest.mark.parametrize(("limits", "expected"), [
    ({"max_width": 0}, "max_width"),
    ({"max_domain_edges": 0}, "max_domain_edges"),
    ({"max_coefficient_bits": 8}, "max_coefficient_bits"),
    ({"max_operations": 0}, "max_operations"),
])
def test_resource_budgets_cover_width_domain_coefficients_and_arithmetic(limits, expected):
    source = specimen([([], [1 << 100]), (["x"], [1]), (["y"], [1]), (["x", "y"], [1])])
    report = request(source, source, [[]], {"identity": [probe([])]}, ["identity"], **limits)

    assert report["status"] == "budget_exceeded"
    assert report["budget"]["limit"] == expected


def test_intermediate_values_cannot_grow_past_the_coefficient_budget():
    source = specimen([([], [4]), (["x"], [0]), (["y"], [0]), (["x", "y"], [0])])
    report = request(
        source, source, [[]], {"square": [{"mul": [probe([]), probe([])]}]},
        ["square"], max_coefficient_bits=3,
    )

    assert report["status"] == "budget_exceeded"
    assert report["budget"]["limit"] == "max_coefficient_bits"
    assert report["budget"]["actual"] == 5


def test_point_budget_is_checked_before_surface_expansion():
    source = specimen([([], [0])])
    source["axes"] = ["axis_%d" % i for i in range(100)]
    report = request(source, source, [[]], {"constant": [{"const": 1}]}, ["constant"], max_points=16)

    assert report["status"] == "budget_exceeded"
    assert report["budget"] == {"limit": "max_points", "actual": 1 << 100, "allowed": 16}


def test_float_coefficients_and_constants_keep_exact_binary_values():
    source = specimen([([], [0.1]), (["x"], [0]), (["y"], [0]), (["x", "y"], [0])])
    report = request(source, source, [[]], {"constant": [{"const": 0.1}]}, ["constant"])

    assert report["result"]["source"]["rows"][0]["values"] == [str(Fraction.from_float(0.1))]


@pytest.mark.parametrize("expression", [
    "x + 1",
    {"probe": {"mask": ["x"], "output": 1}},
    {"probe": {"mask": ["x", "x"], "output": 0}},
    {"add": []},
    {"const": True},
])
def test_malformed_or_unsafe_expression_syntax_is_rejected(expression):
    source = specimen([([], [0]), (["x"], [1]), (["y"], [0]), (["x", "y"], [0])])
    with pytest.raises(ValueError):
        request(source, source, [[]], {"bad": [expression]}, ["bad"])


def test_worker_discovers_and_invokes_zero_forward_operator(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "python"))
    from worker_protocol import worker_ops
    from worker_op_specimen_operator import op_specimen_operator

    source = specimen([([], [2]), (["x"], [1]), (["y"], [0]), (["x", "y"], [0])])
    req = {
        "op": "specimen_operator",
        "source": source,
        "surrogate": source,
        "domain": [[], ["x"], ["y"], ["x", "y"]],
        "operators": {"identity": [probe([], 0)]},
        "steps": ["identity"],
    }
    assert "specimen_operator" in worker_ops()
    response = op_specimen_operator(None, req)
    assert response[0]["done"]["n_forward"] == 0
    assert response[0]["done"]["output"]["value"]["status"] == "transportable"


@pytest.mark.parametrize("status", ["different", "not_admissible", "budget_exceeded"])
def test_worker_reports_failed_studies_as_errors_with_nonzero_exit(status, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "python"))
    from worker_op_specimen_operator import op_specimen_operator

    source = specimen([([], [0]), (["x"], [1]), (["y"], [0]), (["x", "y"], [0])])
    surrogate = specimen([([], [1]), (["x"], [1]), (["y"], [2]), (["x", "y"], [0])])
    req = {
        "op": "specimen_operator",
        "source": source,
        "surrogate": surrogate,
        "domain": [[]],
        "operators": {"identity": [probe([])]},
        "steps": ["identity"],
    }
    if status == "not_admissible":
        surrogate = specimen([([], [0]), (["x"], [1]), (["y"], [2]), (["x", "y"], [0])])
        req["surrogate"] = surrogate
        req["operators"] = {"read_y": [probe(["y"])]}
        req["steps"] = ["read_y"]
    elif status == "budget_exceeded":
        req["limits"] = {"max_steps": 0}
    worker = SimpleNamespace(exit_code=0)

    response = op_specimen_operator(worker, req)

    assert "error" in response[0] and "done" not in response[0]
    assert response[0]["error"]["type"] == "OperatorStudyFailure"
    assert response[0]["error"]["report"]["status"] == status
    assert worker.exit_code == 1
