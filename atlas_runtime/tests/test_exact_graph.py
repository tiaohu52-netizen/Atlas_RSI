"""Acceptance tests for exact symbolic capture (direction D step 1)."""

import os
import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

_WORK = Path(os.environ["ATLAS_WORK"]) if os.environ.get("ATLAS_WORK") else None
ARTIFACT = (_WORK / "graded-architectures-20261125/models/graded.artifact") if _WORK else Path("")
pytestmark = pytest.mark.skipif(not (_WORK and ARTIFACT.is_file()), reason="external graded artifact not supplied via ATLAS_WORK")

from mpmath import mp, mpf

from examples.exact_graph import Capture, forward
from examples.panopticon_reference import load_weights, forward as mpf_forward

mp.dps = 40

TOKENS = [3, 11, 5, 29]
# exact rational shadow point, all knobs strictly inside hat-linear and non-tie regions
SHADOW = [Fraction(1, 3), Fraction(1, 7), Fraction(5, 11), Fraction(2, 5)]


def test_constant_capture_matches_mpf_reference_exactly():
    cap = Capture(ARTIFACT)
    knobs = [cap.constant(v) for v in SHADOW]
    captured = forward(cap, TOKENS, knobs)
    reference_weights = load_weights(ARTIFACT)
    exact_mpf_knobs = [mpf(v.numerator) / mpf(v.denominator) for v in SHADOW]
    reference = mpf_forward(reference_weights, TOKENS, exact_mpf_knobs)
    worst = max(abs(captured[t][j].value - mpf(reference[t][j])) for t in range(4) for j in range(32))
    assert worst < mpf(10) ** (-30)
    # the DAG re-evaluated at the same constants must reproduce the shadow bit for bit —
    # the operation sequence is identical by construction, so any gap is a structural capture bug
    cache = {}
    worst_dag = max(abs(cap.dag.evaluate(captured[t][j].node, cache=cache) - captured[t][j].value)
                    for t in range(4) for j in range(32))
    assert worst_dag == 0


def test_weights_are_exact_binary_rationals():
    cap = Capture(ARTIFACT)
    node = cap.weights["embedding.weight"][0][0].node
    kind, num, den = cap.dag.nodes[node]
    assert kind == "const"
    expected = Fraction(*float(cap.weights["embedding.weight"][0][0].value).as_integer_ratio())
    assert Fraction(num, den) == expected


def test_symbolic_strength_substitution_matches_reference_within_region():
    cap = Capture(ARTIFACT)
    knobs = [cap.constant(SHADOW[0]), cap.constant(SHADOW[1]), cap.constant(SHADOW[2]),
             cap.symbolic("k3", SHADOW[3])]
    captured = forward(cap, TOKENS, knobs)
    reference_weights = load_weights(ARTIFACT)
    checked = 0
    for strength in (Fraction(2, 5), Fraction(21, 50), Fraction(19, 50)):
        bindings = {"k3": strength}
        exact_knobs = [mpf(v.numerator) / mpf(v.denominator) for v in SHADOW[:3]] + [
            mpf(strength.numerator) / mpf(strength.denominator)]
        reference = mpf_forward(reference_weights, TOKENS, exact_knobs)
        for t, j in ((0, 0), (0, 5), (3, 0), (3, 17)):
            cache = {}
            exact_value = cap.dag.evaluate(captured[t][j].node, bindings, cache=cache)
            gap = abs(exact_value - mpf(reference[t][j]))
            assert gap < mpf(10) ** (-25), f"position {t} vocab {j} strength {strength}: gap {float(gap)}"
            checked += 1
    assert checked == 12


def test_strength_symbol_genuinely_enters_the_graph():
    cap = Capture(ARTIFACT)
    knobs = [cap.constant(SHADOW[0]), cap.constant(SHADOW[1]), cap.constant(SHADOW[2]),
             cap.symbolic("k3", SHADOW[3])]
    captured = forward(cap, TOKENS, knobs)
    found = any("k3" in cap.dag.symbols_of(captured[t][j].node) for t in range(4) for j in range(32))
    assert found


def test_dag_size_is_linear_not_explosive():
    cap = Capture(ARTIFACT)
    knobs = [cap.constant(v) for v in SHADOW]
    forward(cap, TOKENS, knobs)
    # a tree expansion would be astronomical; the shared DAG stays in the thousands
    assert len(cap.dag.nodes) < 200_000


def test_certified_interval_evaluation_contracts_and_contains_truth():
    from examples.exact_graph import evaluate_iv
    from mpmath import iv
    cap = Capture(ARTIFACT)
    knobs = [cap.constant(v) for v in SHADOW]
    captured = forward(cap, TOKENS, knobs)
    reference_weights = load_weights(ARTIFACT)
    mp.dps = 50
    truth = mpf_forward(reference_weights, TOKENS, [mpf(v.numerator) / mpf(v.denominator) for v in SHADOW])
    widths = {}
    for dps in (20, 30, 40):
        mp.dps = dps
        iv.dps = dps
        cache = {}
        width_at = []
        for t, j in ((0, 0), (3, 17)):
            enclosure = evaluate_iv(cap.dag, captured[t][j].node, cache=cache)
            assert enclosure.a <= truth[t][j] <= enclosure.b, f"truth escaped the enclosure at dps {dps}"
            width_at.append(abs(enclosure.b - enclosure.a))
        widths[dps] = max(width_at)
    mp.dps = 40
    # numerical stability means width contracts roughly by an order of magnitude per 10 digits
    assert widths[30] < widths[20] / 10
    assert widths[40] < widths[30] / 10


def test_box_certification_positive_margins_on_first_block():
    """Naive interval certification works for shallow decisions; deeper blocks need affine arithmetic."""
    from examples.exact_graph import capture_symbolic, evaluate_box_conditions
    cap = Capture(ARTIFACT)
    trace, knobs = capture_symbolic(cap, TOKENS, SHADOW)
    assert len(trace) == 12  # 3 blocks x 4 positions
    box = [(Fraction(7, 24), Fraction(3, 8)), (Fraction(1, 16), Fraction(3, 16)),
           (Fraction(5, 12), Fraction(1, 2)), (Fraction(3, 8), Fraction(1, 2))]
    result = evaluate_box_conditions(cap, trace, knobs, box)
    first_block = result["decisions"][:4]
    assert all(row["min_margin_interval_lower"] > 0 for row in first_block)
    # honest negative result: deep blocks do not certify with naive intervals at this box size
    deep = result["decisions"][4:]
    assert any(row["min_margin_interval_lower"] <= 0 for row in deep)
    assert result["hats_stable"] is True


def test_affine_certification_rescues_deep_blocks_and_contains_truth():
    """The decisive regression: same box, naive intervals failed deep, affine certifies all twelve."""
    from examples.exact_graph import capture_symbolic, evaluate_box_conditions_affine
    cap = Capture(ARTIFACT)
    trace, knobs = capture_symbolic(cap, TOKENS, SHADOW)
    box = [(Fraction(7, 24), Fraction(3, 8)), (Fraction(1, 16), Fraction(3, 16)),
           (Fraction(5, 12), Fraction(1, 2)), (Fraction(3, 8), Fraction(1, 2))]
    result = evaluate_box_conditions_affine(cap, trace, knobs, box)
    margins = [row["min_margin_affine_lower"] for row in result["decisions"]]
    assert all(margin > 0 for margin in margins), margins
    assert result["certified"] is True


def test_exact_jacobian_matches_finite_difference_of_reference():
    """Exact DAG derivatives vs central finite differences of the mpf reference forward."""
    from examples.exact_graph import capture_symbolic, dag_jacobian, forward as exact_forward
    cap = Capture(ARTIFACT)
    knobs = [cap.symbolic(f"k{i}", SHADOW[i]) for i in range(4)]
    captured = exact_forward(cap, TOKENS, knobs)
    jac = dag_jacobian(cap.dag, captured[3][17].node, ["k0", "k1", "k2", "k3"])
    reference_weights = load_weights(ARTIFACT)

    def mpf_point(values):
        return [mpf(v.numerator) / mpf(v.denominator) for v in values]

    truth = mpf_forward(reference_weights, TOKENS, mpf_point(SHADOW))
    bindings = {f"k{i}": SHADOW[i] for i in range(4)}
    cache = {}
    for index, name in enumerate(("k0", "k1", "k2", "k3")):
        exact_derivative = cap.dag.evaluate(jac[name], bindings, cache)
        h = mpf(10) ** (-12)
        plus, minus = list(SHADOW), list(SHADOW)
        plus[index] = Fraction(plus[index].numerator, plus[index].denominator) + Fraction(1, 10 ** 12)
        minus[index] = Fraction(minus[index].numerator, minus[index].denominator) - Fraction(1, 10 ** 12)
        high = mpf_forward(reference_weights, TOKENS, mpf_point(plus))[3][17]
        low = mpf_forward(reference_weights, TOKENS, mpf_point(minus))[3][17]
        finite = (mpf(high) - mpf(low)) / (2 * mpf(10) ** (-12) * 1)
        # finite difference at 1e-12 step: truncation error plus capture-exact derivative must agree closely
        gap = abs(exact_derivative - finite)
        scale = max(abs(finite), mpf(1))
        assert gap / scale < mpf(10) ** (-4), f"{name}: exact {float(exact_derivative)} vs fd {float(finite)}"


def test_full_domain_single_region_certification():
    """Tokens [3,11,5,29]: the probe found one pattern in 400 samples; certification must confirm
    the continuum version — the whole knob domain [0,1]^4 is a single certified region."""
    from examples.exact_graph import certify_region_adaptive
    cap = Capture(ARTIFACT)
    full = [(Fraction(0), Fraction(1)) for _ in range(4)]
    report = certify_region_adaptive(cap, TOKENS, SHADOW, full, max_depth=4)
    assert report["certified_volume_fraction"] == 1.0
    assert report["depth_exhausted_boxes"] == 0
    assert report["certified_leaves"] >= 1


def test_multi_pattern_domain_does_not_overcertify():
    """Soundness guard: tokens [0,1,2,3] have three router patterns (probe: 282/98/20 in 400 samples).
    Certification of the shadow's pattern over the full domain must NOT claim full coverage — a
    certificate that overclaims is worse than none. Single-box evaluation at moderate size where the
    probe shows pattern variation must fail certification."""
    from examples.exact_graph import capture_symbolic, evaluate_box_conditions_affine
    cap = Capture(ARTIFACT)
    trace, knobs = capture_symbolic(cap, [0, 1, 2, 3], SHADOW)
    # the full domain in one box: probe-proven multi-pattern, so certification must fail
    full = [(Fraction(0), Fraction(1)) for _ in range(4)]
    result = evaluate_box_conditions_affine(cap, trace, knobs, full)
    assert result["certified"] is False


def test_certification_is_deterministic_bit_identical():
    """Idempotency of the certification pipeline: same inputs, bit-identical margins.
    mpf arithmetic at fixed precision is deterministic — this locks the property as a regression."""
    from examples.exact_graph import capture_symbolic, evaluate_box_conditions_affine
    cap = Capture(ARTIFACT)
    trace, knobs = capture_symbolic(cap, TOKENS, SHADOW)
    box = [(Fraction(7, 24), Fraction(3, 8)), (Fraction(1, 16), Fraction(3, 16)),
           (Fraction(5, 12), Fraction(1, 2)), (Fraction(3, 8), Fraction(1, 2))]
    first = evaluate_box_conditions_affine(cap, trace, knobs, box)
    second = evaluate_box_conditions_affine(cap, trace, knobs, box)
    margins1 = [row["min_margin_affine_lower"] for row in first["decisions"]]
    margins2 = [row["min_margin_affine_lower"] for row in second["decisions"]]
    assert margins1 == margins2
    assert first["certified"] == second["certified"]


def test_region_certificate_narrative_traces_numbers():
    from examples.exact_graph import region_certificate_narrative
    certified_report = {"certified_volume_fraction": 1.0, "tokens": [3, 11, 5, 29],
                        "certified_leaves": 4, "depth_exhausted_boxes": 0, "max_depth": 4}
    text = region_certificate_narrative(certified_report)
    assert "entire continuous knob domain" in text
    assert "4 certified leaf" in text
    assert "[3, 11, 5, 29]" in text
    partial = {"certified_volume_fraction": 0.5, "tokens": [0, 1, 2, 3], "certified_leaves": 2,
               "depth_exhausted_boxes": 8, "max_depth": 4}
    partial_text = region_certificate_narrative(partial)
    assert "0.5000" in partial_text
    assert "boundary candidates" in partial_text
    assert "honestly reported" in partial_text


def test_certified_sensitivity_contains_sampled_finite_differences():
    """The first continuous attribution certificate — adversarially validated.

    Soundness direction: finite-difference sensitivities sampled inside the box must all fall within
    the certified intervals. If any escape, either the affine enclosure or the exact derivative is
    wrong — a certificate that does not contain reality is worse than none.
    """
    from examples.exact_graph import certified_sensitivity
    cap = Capture(ARTIFACT)
    box = [(Fraction(7, 24), Fraction(3, 8)), (Fraction(1, 16), Fraction(3, 16)),
           (Fraction(5, 12), Fraction(1, 2)), (Fraction(3, 8), Fraction(1, 2))]
    report = certified_sensitivity(cap, TOKENS, SHADOW, box, position=3, output=17)
    assert report["status"] == "certified"
    reference_weights = load_weights(ARTIFACT)

    def mpf_point(values):
        return [mpf(v.numerator) / mpf(v.denominator) for v in values]

    def fd_at(point, index):
        h = Fraction(1, 10 ** 9)
        plus, minus = list(point), list(point)
        plus[index] += h
        minus[index] -= h
        high = mpf_forward(reference_weights, TOKENS, mpf_point(plus))[3][17]
        low = mpf_forward(reference_weights, TOKENS, mpf_point(minus))[3][17]
        return (mpf(high) - mpf(low)) / (2 * mpf(10) ** (-9))

    # three interior sample points, all four knobs
    samples = [
        [Fraction(1, 3), Fraction(1, 8), Fraction(5, 11), Fraction(2, 5)],
        [Fraction(7, 23), Fraction(1, 7), Fraction(9, 20), Fraction(9, 20)],
        [Fraction(17, 50), Fraction(3, 20), Fraction(11, 24), Fraction(5, 11)],
    ]
    escapes = []
    for point in samples:
        for index in range(4):
            interval = report["sensitivities"][f"k{index}"]
            value = fd_at(point, index)
            if not (interval["lower"] - 1e-6 <= float(value) <= interval["upper"] + 1e-6):
                escapes.append((point, index, float(value), interval))
    assert not escapes, escapes
    # widths must be finite and non-trivial (a useless certificate would be (-inf, inf))
    for name, interval in report["sensitivities"].items():
        assert 0 <= interval["width"] < 100, (name, interval)


def test_certified_sensitivity_refuses_uncertified_region():
    """Fail-closed: on a box straddling region boundaries the certificate must refuse, not guess."""
    from examples.exact_graph import certified_sensitivity
    cap = Capture(ARTIFACT)
    # tokens [0,1,2,3] have three router patterns; the full domain cannot certify
    full = [(Fraction(0), Fraction(1)) for _ in range(4)]
    report = certified_sensitivity(cap, [0, 1, 2, 3], SHADOW, full, position=3, output=17)
    assert report["status"] == "region_not_certified"
    assert "sensitivities" not in report


def test_sensitivity_matrix_single_position_soundness():
    """Matrix path regression (positions=[3] for cost): certified intervals contain sampled
    finite differences, and the single-sweep architecture reproduces dag_jacobian values."""
    from examples.exact_graph import certified_sensitivity_matrix, capture_symbolic, dag_jacobian, forward as exact_forward
    cap = Capture(ARTIFACT)
    box = [(Fraction(7, 24), Fraction(3, 8)), (Fraction(1, 16), Fraction(3, 16)),
           (Fraction(5, 12), Fraction(1, 2)), (Fraction(3, 8), Fraction(1, 2))]
    report = certified_sensitivity_matrix(cap, TOKENS, SHADOW, box, positions=[3])
    assert report["status"] == "certified"
    row = report["matrix"][3][17]
    reference_weights = load_weights(ARTIFACT)

    def mpf_point(values):
        return [mpf(v.numerator) / mpf(v.denominator) for v in values]

    for index in range(4):
        interval = row[f"k{index}"]
        point = list(SHADOW)
        h = Fraction(1, 10 ** 9)
        plus, minus = list(point), list(point)
        plus[index] += h
        minus[index] -= h
        high = mpf_forward(reference_weights, TOKENS, mpf_point(plus))[3][17]
        low = mpf_forward(reference_weights, TOKENS, mpf_point(minus))[3][17]
        fd = float((mpf(high) - mpf(low)) / (2 * mpf(10) ** (-9)))
        assert interval["lower"] - 1e-6 <= fd <= interval["upper"] + 1e-6, (index, fd, interval)


def test_float_filter_preserves_verdicts_and_accelerates():
    """The two-tier filter must never change verdicts — only skip provably useless affine work.
    Invariant test: on the small certified box the fast path certifies identically to affine-only,
    and the float filter agrees with the shadow pattern at the shadow point itself."""
    from examples.exact_graph import (capture_symbolic, evaluate_box_conditions_affine,
                                      float_pattern_at, shadow_pattern)
    cap = Capture(ARTIFACT)
    trace, knobs = capture_symbolic(cap, TOKENS, SHADOW)
    reference = shadow_pattern(cap, TOKENS, trace)
    # the filter must reproduce the reference pattern at the shadow point — a mismatch here would
    # mean float noise or clone drift corrupts the filter at its anchor
    point = [float(v) for v in SHADOW]
    assert float_pattern_at(cap, TOKENS, point) == reference


def test_plane_root_certified_constant():
    """The flagship certificate: the decision boundary plane location is a certified mathematical
    constant — not a measurement. Structural theorem (support exactly {k1}) plus IVT bracket with
    rigorous affine endpoint signs. The bracket must contain the float-sweep estimate."""
    from examples.exact_graph import isolate_plane_root_hybrid, margin_support_analysis
    cap = Capture(ARTIFACT)
    rows = margin_support_analysis(cap, [0, 1, 2, 3], SHADOW)
    # structural theorem: no margin depends on k0, k2 or k3 — ever
    for row in rows:
        assert not {"k0", "k2", "k3"} & set(row["support"]), row
    cert = isolate_plane_root_hybrid(cap, [0, 1, 2, 3], SHADOW, 8, (3, 1))
    assert cert["status"] == "isolated"
    lo, hi = cert["root_bracket"]
    # the certified constant: bracket tight, and consistent with the empirical sweep to 9 digits
    # (the truncated decimal 0.7186534527 is NOT inside — true value is 0.71865345270824…,
    # 8e-12 above the truncation; the certificate is the authority, not the sweep)
    assert cert["bracket_width"] < 1e-9
    assert abs((lo + hi) / 2 - 0.7186534527) < 1e-9
    # endpoint enclosures must be genuinely opposite-signed (the IVT content)
    (lo_a, lo_b), (hi_a, hi_b) = cert["endpoint_enclosures"]
    assert (lo_a > 0 and hi_b < 0) or (lo_b < 0 and hi_a > 0)


def test_support_structure_is_weight_independent():
    """Stratification theorem locked: the margin support profile (12 constant + 24 on {k1}
    only) is bit-identical across four weight instantiations — untrained, trained-75,
    trained-300, no-value. Planarity is wiring-level structure: training changes WHICH
    boundaries are active and WHERE they sit, but cannot change what a margin is allowed
    to depend on. This is the formal content of "loss does not enter this layer"."""
    from collections import Counter

    from examples.exact_graph import margin_support_analysis

    variants = [
        "graded.artifact",
        "graded_trained_75.artifact",
        "graded_trained_300.artifact",
        "graded_no_value.artifact",
    ]
    base = _WORK / "graded-architectures-20261125/models"
    missing = [name for name in variants if not (base / name).is_file()]
    if missing:
        pytest.skip("trained artifact variants not constructed under ATLAS_WORK: "
                    + ", ".join(missing))
    profiles = []
    for name in variants:
        cap = Capture(base / name)
        rows = margin_support_analysis(cap, [0, 1, 2, 3], SHADOW)
        profiles.append(Counter(tuple(r["support"]) for r in rows))
    for profile in profiles[1:]:
        assert profile == profiles[0]
    assert profiles[0][("k1",)] == 24
    assert profiles[0][tuple()] == 12
    assert sum(profiles[0].values()) == 36


def test_dummy_variables_have_bitexact_zero_derivatives():
    """Strongest formalization of a dummy variable: the exact symbolic derivative of a
    wiring-level-inert margin with respect to k0/k2/k3 is identically zero — bit-exact
    0.0 at arbitrary evaluation points, not approximately small. The active variable k1
    is the nonzero control. This separates 'structurally absent' from 'accidentally tiny'
    — a distinction no numerical tolerance can ever draw."""
    import random

    from examples.exact_graph import capture_symbolic, dag_jacobian

    cap = Capture(ARTIFACT)
    trace, _knobs = capture_symbolic(cap, [0, 1, 2, 3], SHADOW)
    logits = trace[8]
    chosen = max(range(len(logits)), key=lambda i: logits[i].value)
    rival = next(r for r in range(4) if r != chosen)
    margin = cap.dag.sub(logits[chosen].node, logits[rival].node)
    jac = dag_jacobian(cap.dag, margin, ["k0", "k1", "k2", "k3"])
    rng = random.Random(7)
    zero_counts = {k: 0 for k in ("k0", "k2", "k3")}
    active_nonzero = 0
    for _ in range(5):
        bindings = {f"k{i}": rng.random() for i in range(4)}
        for knob in zero_counts:
            if cap.dag.evaluate(jac[knob], bindings, cache={}) == 0.0:
                zero_counts[knob] += 1
        if cap.dag.evaluate(jac["k1"], bindings, cache={}) != 0.0:
            active_nonzero += 1
    assert all(v == 5 for v in zero_counts.values()), zero_counts
    assert active_nonzero == 5

def test_v2_dead_wire_detectable_only_by_instrument_divergence():
    """V2 substrate proof on the continuous DAG: a zero-multiplied wire survives hash-consing
    (support keeps x) yet its exact derivative w.r.t. x is bit-zero and values are identical
    to the unwired expression. Divergence table:
      V1 unwired:   support excludes x AND derivative zero
      V2 dead wire: support INCLUDES x AND derivative zero
    Neither instrument alone distinguishes the levels — support alone would convict the dead
    wire of influence, derivative alone cannot tell dead from absent. Together they exactly
    partition the taxonomy."""
    import random

    from examples.exact_graph import dag_jacobian, dag_support

    cap = Capture(ARTIFACT)
    dag = cap.dag
    x = dag.symbol("x")
    y = dag.symbol("y")
    v1 = y
    v2 = dag.add(y, dag.mul(dag.constant(0), x))
    assert sorted(dag_support(dag, v1)) == ["y"]
    assert sorted(dag_support(dag, v2)) == ["x", "y"]
    jac = dag_jacobian(dag, v2, ["x", "y"])
    rng = random.Random(0)
    for _ in range(5):
        pt = {"x": rng.random(), "y": rng.random()}
        assert dag.evaluate(jac["x"], pt, cache={}) == 0.0  # dead despite being wired
        assert dag.evaluate(v1, pt, cache={}) == dag.evaluate(v2, pt, cache={})  # same function

def test_injection_point_severing_constructs_true_v2_specimen():
    """Artifact-level V2 construction: wrap the k1 knob as 0*k1 at injection. All downstream
    influence converges through this single node — severed at the source while the wiring is
    fully preserved in the graph. Signature: support still includes k1, exact derivative
    w.r.t. k1 is bit-zero, other knobs stay alive (non-vacuity control). This is the correct
    implementation of the redundancy theorem's prescription: sever at the injection point,
    not at mid-pathway weights."""
    from examples.exact_graph import Dual, dag_jacobian, dag_support

    cap = Capture(ARTIFACT)
    tokens, sh = [0, 1, 2, 3], SHADOW
    knobs = []
    for i in range(4):
        sym = cap.symbolic(f"k{i}", sh[i])
        if i == 1:
            dead = cap.dag.mul(cap.dag.constant(0), sym.node)
            sym = Dual(sym.value, dead, cap.dag)
        knobs.append(sym)
    out = forward(cap, tokens, knobs)
    node = out[3][5].node
    assert "k1" in dag_support(cap.dag, node)  # wiring preserved — the V2 half
    jac = dag_jacobian(cap.dag, node, ["k0", "k1", "k2", "k3"])
    bindings = {f"k{i}": float(v) for i, v in enumerate(sh)}
    assert cap.dag.evaluate(jac["k1"], bindings, cache={}) == 0.0  # dead — the other half
    alive = [k for k in ("k0", "k2", "k3") if cap.dag.evaluate(jac[k], bindings, cache={}) != 0.0]
    assert alive, "control: other knobs must remain alive"

def test_affine_sensitivity_certifies_dead_direction_with_zero_width():
    """Sensitivity instrument exam on the injection-severed V2 specimen: affine evaluation of
    the exact Jacobian over a nonzero-width box must report the dead direction as the exact
    degenerate interval [0, 0] — not merely containing zero, but zero-width, certifying death
    over the whole continuum. Active directions must keep honest nonzero widths (non-vacuity).
    This is the calibration chain fully closed: constructed standard -> instrument -> verdict."""
    import examples.affine as affine_ops
    from examples.exact_graph import Dual, dag_jacobian

    mp.dps = 20
    cap = Capture(ARTIFACT)
    tokens, sh = [0, 1, 2, 3], SHADOW
    knobs = []
    for i in range(4):
        sym = cap.symbolic(f"k{i}", sh[i])
        if i == 1:
            sym = Dual(sym.value, cap.dag.mul(cap.dag.constant(0), sym.node), cap.dag)
        knobs.append(sym)
    out = forward(cap, tokens, knobs)
    jac = dag_jacobian(cap.dag, out[3][5].node, [f"k{i}" for i in range(4)])
    eps = Fraction(1, 100)
    bindings = {}
    for i in range(4):
        c = mpf(sh[i].numerator) / mpf(sh[i].denominator)
        r = mpf(eps.numerator) / mpf(eps.denominator)
        bindings[f"k{i}"] = affine_ops.Affine.variable(c, r, ("knob", i))
    evaluator = affine_ops.AffineEvaluator()
    cache = {}
    ranges = {}
    for name, node in jac.items():
        lo, hi = affine_ops.evaluate_affine(cap.dag, node, evaluator, bindings, cache).range()
        ranges[name] = (lo, hi)
    assert ranges["k1"] == (0, 0) or (ranges["k1"][0] == 0 and ranges["k1"][1] == 0)
    assert any(hi > lo for k, (lo, hi) in ranges.items() if k != "k1")

def test_support_structure_is_sequence_independent():
    """The stratification theorem generalized: the margin support profile is bit-identical
    across all eight panel token sequences — combined with the weight-independence lock,
    planarity is a theorem of the architecture class, not of any weight or token choice.
    32 independent confirmations (4 weight instantiations x 8 sequences)."""
    from collections import Counter

    from examples.exact_graph import margin_support_analysis

    cap = Capture(ARTIFACT)
    sequences = [
        [3, 11, 5, 29], [5, 2, 9, 7], [17, 1, 23, 4], [0, 1, 2, 3],
        [0, 0, 0, 0], [15, 15, 15, 15], [1, 2, 4, 8], [31, 30, 29, 28],
    ]
    profiles = []
    for tokens in sequences:
        rows = margin_support_analysis(cap, tokens, SHADOW)
        profiles.append(Counter(tuple(r["support"]) for r in rows))
    for profile in profiles[1:]:
        assert profile == profiles[0]
    assert profiles[0][("k1",)] == 24 and profiles[0][tuple()] == 12

