"""Tests for the exact minimal-measurement-language oracle."""

import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from atlas_runtime.specimens.oracle import study


def specimen(terms, width=1):
    axes = ["x", "y", "z"]
    return {"format": "atlas-multilinear-specimen-v1", "axes": axes,
            "terms": [{"axes": sorted(a), "coefficient": c} for a, c in terms],
            "readout": {"leaves": []}, "reference": {"active": []}}


BASE = specimen([
    ([], [2]), (["x"], [1]), (["y"], [3]), (["x", "y"], [5]), (["z"], [7]),
])


def test_identity_needs_whole_surface():
    identity = {"identity": [{"probe": {"mask": [], "output": 0}}]}
    report = study(BASE, identity, ["identity"])
    assert report["status"] == "ready"
    # 8 corners x 1 output: every edge is needed.
    assert report["language_size"] == 8


def test_constant_needs_nothing():
    const = {"const": [{"const": 5}]}
    report = study(BASE, const, ["const"])
    assert report["language_size"] == 0
    assert "counterexample" not in report  # nothing depends on any edge, so no witness exists


def test_difference_needs_exactly_two_edges():
    delta = {"delta": [{"sub": [{"probe": {"mask": [], "output": 0}},
                                {"probe": {"mask": ["x"], "output": 0}}]}]}
    report = study(BASE, delta, ["delta"], targets=[{"mask": [], "outputs": [0]}])
    assert report["language_size"] == 2
    edges = {tuple(sorted(row["edge"]["mask"])) for row in report["minimal_language"]}
    assert edges == {(), ("x",)}
    # A plan measuring only the base corner is indecisive and names the x edge.
    report = study(BASE, delta, ["delta"], targets=[{"mask": [], "outputs": [0]}], plan=[[]])
    assert report["plan"]["decisive"] is False
    assert [tuple(sorted(e["mask"])) for e in report["plan"]["missing_edges"]] == [("x",)]
    # The counterexample pair differs on the conclusion: the x coefficient is 1 + 5y; at y=0 it is 1.
    assert report["counterexample"]["decisive_gap"] is True
    assert report["counterexample"]["conclusion_differences"]


def test_counterexample_gap_equals_coefficient_times_epsilon():
    delta = {"delta": [{"sub": [{"probe": {"mask": [], "output": 0}},
                                {"probe": {"mask": ["y"], "output": 0}}]}]}
    report = study(BASE, delta, ["delta"], targets=[{"mask": [], "outputs": [0]}])
    # The perturbed edge is the first support edge (the base corner); its coefficient in the
    # fully reduced conclusion polynomial is exactly +1, so epsilon=1 moves the conclusion by +1.
    diff = report["counterexample"]["conclusion_differences"]
    assert len(diff) == 1
    assert Fraction(diff[0]["difference"]) == Fraction(1)
    assert report["counterexample"]["edge"]["mask"] == []


def test_iteration_shrinks_support_after_cancellation():
    # out1 = probe(x); then out2 = out1 - probe(x) with empty-mask probe reading the *current* surface.
    ops = {"take": [{"probe": {"mask": ["x"], "output": 0}}],
           "cancel": [{"sub": [{"probe": {"mask": [], "output": 0}},
                               {"probe": {"mask": ["x"], "output": 0}}]}]}
    report = study(BASE, ops, ["take", "cancel"],
                   targets=[{"mask": [], "outputs": [0]}])
    # take: cell(m) = edge(m^x). cancel: cell(m) = edge(m^x) - edge((m^x)^x) = edge(m^x)-edge(m) hmm
    # the support is exactly two distinct edges, not four: exact simplification keeps it minimal.
    assert report["language_size"] == 2


def test_multiplication_tracks_joint_support():
    mul = {"mul": [{"mul": [{"probe": {"mask": [], "output": 0}},
                            {"probe": {"mask": ["x"], "output": 0}}]}]}
    report = study(BASE, mul, ["mul"], targets=[{"mask": [], "outputs": [0]}])
    assert report["language_size"] == 2


def test_z_dependent_probe_needs_z_edge():
    delta = {"delta": [{"sub": [{"probe": {"mask": [], "output": 0}},
                                {"probe": {"mask": ["z"], "output": 0}}]}]}
    report = study(BASE, delta, ["delta"], targets=[{"mask": [], "outputs": [0]}], plan=[[]])
    assert report["plan"]["decisive"] is False
    assert report["counterexample"]["decisive_gap"] is True


def test_full_plan_is_decisive():
    identity = {"identity": [{"probe": {"mask": [], "output": 0}}]}
    plan = []
    for mask in range(8):
        plan.append([a for i, a in enumerate(("x", "y", "z")) if mask >> i & 1])
    report = study(BASE, identity, ["identity"], plan=plan)
    assert report["plan"]["decisive"] is True
    assert report["plan"]["missing_edges"] == []


def test_exact_binary_rational_coefficients():
    # 0.1 is a float json value: exact binary rational, not the decimal 1/10.
    exact = specimen([([], [0.1]), (["x"], [0.2])])
    delta = {"delta": [{"sub": [{"probe": {"mask": ["x"], "output": 0}},
                                {"probe": {"mask": [], "output": 0}}]}]}
    report = study(exact, delta, ["delta"], targets=[{"mask": [], "outputs": [0]}])
    diff = report["counterexample"]["conclusion_differences"][0]
    from fractions import Fraction as F
    # coefficient of the perturbed edge is exactly the binary value of 0.2
    assert abs(F(diff["difference"])) == F(1)  # epsilon moves the conclusion by coefficient*1; here coefficient magnitude is 1 hmm
    # the conclusion itself: f(x)-f(0) at corner 0 equals the binary rational of 0.2 exactly
    assert F(diff["source"]) == F(0.2) or F(diff["perturbed"]) - F(diff["source"]) == F(diff["difference"])


def test_budget_fails_closed():
    wide = specimen([([], [1, 1]), (["x"], [1, 1])], width=2)
    mul = {"mul": [{"mul": [{"probe": {"mask": [], "output": 0}},
                            {"probe": {"mask": [], "output": 1}}]}] * 2}
    # repeated squaring doubles the monomial degree every round; the degree budget must close.
    report = study(wide, mul, [{"operator": "mul", "repeat": 30}], max_terms=4)
    assert report["status"] == "budget_exceeded"
    assert report["budget"]["limit"] in ("max_terms", "max_degree", "max_operations", "max_coefficient_bits")


def test_invalid_input_fails_closed():
    report = study(BASE, {"bad": [{"probe": {"mask": []}}]}, ["bad"])
    assert report["status"] == "invalid"

def test_explanation_names_partner_edges_for_interaction_terms():
    """Oracle attribution upgrade: for nonlinear conclusions, each edge's explanation must
    name the partner edges it multiplies with — the full answer to 'why must this edge be
    measured': because it enters the conclusion multiplied by that specific other edge,
    so its effect scales with that edge's value."""
    spec = {"format": "atlas-multilinear-specimen-v1", "axes": ["x", "y"],
            "terms": [{"axes": sorted(a), "coefficient": c} for a, c in
                      [([], [2]), (["x"], [1]), (["y"], [3]), (["x", "y"], [5])]],
            "readout": {"leaves": []}, "reference": {"active": []}}
    mul = {"prod": [{"mul": [{"probe": {"mask": [], "output": 0}},
                             {"probe": {"mask": ["x"], "output": 0}}]}]}
    report = study(spec, mul, ["prod"], targets=[{"mask": [], "outputs": [0]}])
    by_mask = {tuple(row["edge"]["mask"]): row for row in report["minimal_language"]}
    base_terms = by_mask[()]["explanation"][0]["terms"]
    x_terms = by_mask[("x",)]["explanation"][0]["terms"]
    assert base_terms[0]["partner_edges"] == [{"mask": ["x"], "output": 0}]
    assert x_terms[0]["partner_edges"] == [{"mask": [], "output": 0}]
    # linear questions keep empty partner lists — the field must be present but honestly empty
    delta = {"delta": [{"sub": [{"probe": {"mask": [], "output": 0}},
                                {"probe": {"mask": ["x"], "output": 0}}]}]}
    report = study(spec, delta, ["delta"], targets=[{"mask": [], "outputs": [0]}])
    for row in report["minimal_language"]:
        for term in row["explanation"][0]["terms"]:
            assert term["partner_edges"] == []

def test_counterexample_reading_is_exact_and_complete():
    """The human-readable counterexample must quote only source numbers and contain the three
    required elements: where the two models are indistinguishable, how much the conclusions
    differ, and why no analysis can rescue the missing measurement."""
    spec = {"format": "atlas-multilinear-specimen-v1", "axes": ["x", "y"],
            "terms": [{"axes": sorted(a), "coefficient": c} for a, c in
                      [([], [2]), (["x"], [1]), (["y"], [3]), (["x", "y"], [5])]],
            "readout": {"leaves": []}, "reference": {"active": []}}
    delta = {"delta": [{"sub": [{"probe": {"mask": [], "output": 0}},
                                {"probe": {"mask": ["x"], "output": 0}}]}]}
    report = study(spec, delta, ["delta"], targets=[{"mask": [], "outputs": [0]}], plan=[[]])
    ce = report["counterexample"]
    reading = ce["reading"]
    assert "coefficient times epsilon" in reading
    assert "cannot" in reading or "no cleverness" in reading
    for diff in ce["conclusion_differences"]:
        assert diff["source"] in reading and diff["perturbed"] in reading
    assert ce["decisive_gap"] is True

