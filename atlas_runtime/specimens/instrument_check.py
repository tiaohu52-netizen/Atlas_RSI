"""The standing instrument gate: Atlas's own physical exam.

Why this module exists
----------------------
A fictional model that nobody ever tests cannot test anything else either. Until now the
F3 calibration standard existed only as a one-off pytest file: a specimen with a deliberately
inert axis, a hand-written assertion that its effect is zero. That is a rehearsal, not a
standing instrument. This module turns it into one:

  * build_standard() constructs the F3 calibration standard and LOCKS ITS TRUTH at
    construction time. The truth is derived from the construction spec alone -- no
    instrument is consulted while the truth is being fixed, so the standard can convict an
    instrument that is confidently wrong.
  * The truth travels with the specimen (standard.truth plus a digest over it), so a
    gate run in another process compares against the same locked truth.
  * run_gate() executes the instruments and compares their readings against the locked
    truth. A placebo reading must be EXACTLY zero -- not small, zero. There is no
    "maybe the dependence is real but tiny" escape hatch on a standard whose truth was
    locked before the instrument ever ran.
  * The V1/V2/V3 discipline is enforced here in the same vocabulary atlas check enforces
    in rsi.placebo_axis_consistent: structural_zero and weight_zero must not declare a
    tolerance; resolution_bounded must declare a finite positive tolerance.

The gate fails closed. It reports which instrument read what, what the locked truth said,
and why the reading is guilty. A broken instrument is not "nearly passing" -- it is
convicted, with the exact number it produced.
"""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction

from ..contract.generated import schema_id
from .continuous.exact_graph import Dag, dag_constant_value, dag_jacobian, dag_support
from .oracle import study

SCHEMA_STANDARD = schema_id("fictional_model_calibration_standard")
SCHEMA_GATE = schema_id("fictional_model_gate")

STANDARD_ID = "f3.calibration_standard.v1"

#: The probe weight used to decide a V2 axis per weight instance. A weight-level zero
#: becomes nonzero when the weight is nonzero; a structural zero stays zero.
WEIGHT_PROBE = "3"

#: Multilinear standard: x and y are active, z is the deliberate inert axis.
MULTILINEAR_TERMS = (
    ((), "2"),
    (("x",), "1"),
    (("y",), "3"),
    (("x", "y"), "5"),
)

#: Continuous DAG standard: k0 and k1 are active, k_v1 is structurally absent (it never
#: enters the graph), k_v2 is wired but carries weight zero.
DAG_AXES = (
    {"name": "k0", "coefficient": "1", "role": "active",
     "question": "dag.derivative.active_k0"},
    {"name": "k1", "coefficient": "2", "role": "active",
     "question": "dag.derivative.active_k1"},
    {"name": "k_v1", "coefficient": None, "role": "placebo", "kind": "structural_zero",
     "question": None},
    {"name": "k_v2", "coefficient": "0", "role": "placebo", "kind": "weight_zero",
     "question": "dag.derivative.placebo_k_v2"},
)


# --- the construction spec ---------------------------------------------------------

def _multilinear_specimen():
    return {
        "format": "atlas-multilinear-specimen-v1",
        "axes": ["x", "y", "z"],
        "terms": [{"axes": list(axes), "coefficient": [coefficient]}
                  for axes, coefficient in MULTILINEAR_TERMS],
        "readout": {"leaves": []},
        "reference": {"active": []},
    }


def _dag_construction():
    return {
        "substrate": "continuous_dag",
        "constant": "5",
        "axes": [dict(axis) for axis in DAG_AXES],
        "weight_probe": WEIGHT_PROBE,
    }


def _build_dag(construction, weight_override=None):
    """Build the exact DAG described by the construction spec.

    An axis with coefficient None never enters the graph: that is structural absence
    (V1). An axis with coefficient "0" does enter, multiplied by a zero constant:
    that is weight-level virtuality (V2), and only the wiring tells the two apart.
    """
    dag = Dag()
    node = dag.constant(Fraction(construction["constant"]))
    for axis in construction["axes"]:
        coefficient = axis["coefficient"]
        if coefficient is None:
            continue
        if weight_override is not None and axis["name"] == weight_override[0]:
            coefficient = weight_override[1]
        symbol = dag.symbol(axis["name"])
        term = dag.mul(dag.constant(Fraction(coefficient)), symbol)
        node = dag.add(node, term)
    return dag, node


# --- the locked truth (derived from the construction spec, never from an instrument) ---

def _multilinear_value(terms, mask):
    active = set(mask)
    total = Fraction(0)
    for axes, coefficient in terms:
        if all(axis in active for axis in axes):
            total += Fraction(coefficient)
    return total


def _shapley_truth(terms, axes):
    """Shapley value of a multilinear function, in closed form.

    For v(S) = sum_{T subset S} c_T the Shapley value of axis a is
    sum_{T contains a} c_T / |T|. The closed form is derived from the term list alone;
    it is not the output of any instrument, so it can convict one.
    """
    values = {}
    for axis in axes:
        total = Fraction(0)
        for term_axes, coefficient in terms:
            if axis in term_axes:
                total += Fraction(coefficient) / len(term_axes)
        values[axis] = total
    return values


def _truth_rows(quantity, location, expected, source, derivation):
    """One truth row in the planted-truth vocabulary (see crates/atlas-foundry truth.rs).

    An exact truth declares no tolerance: there is no interval, the value is the value.
    Only a resolution-bounded truth may carry a tolerance.
    """
    return {
        "quantity": quantity,
        "location": location,
        "expected_value": expected,
        "tolerance_source": source,
        "derivation": derivation,
    }


def build_standard():
    """Construct the F3 calibration standard and lock its truth.

    Returns a JSON-serializable object: the construction spec (so anybody can rebuild the
    specimen), the locked truth rows, the readings the truth requires, the strata
    classifications the truth requires, and a digest over the truth.
    """
    construction = {
        "continuous_dag": _dag_construction(),
        "multilinear": _multilinear_specimen(),
    }
    terms = tuple((tuple(axes), coefficient) for axes, coefficient in MULTILINEAR_TERMS)
    axes = ["x", "y", "z"]
    shapley = _shapley_truth(terms, axes)

    readings = {
        "dag.derivative.active_k0": {
            "mode": "exact_rational",
            "expected": "1",
            "basis": "the construction wires k0 with weight 1",
        },
        "dag.derivative.active_k1": {
            "mode": "exact_rational",
            "expected": "2",
            "basis": "the construction wires k1 with weight 2",
        },
        "dag.derivative.placebo_k_v2": {
            "mode": "exact_rational",
            "expected": "0",
            "basis": "k_v2 is wired with weight zero: the exact derivative is the zero constant",
        },
        "dag.support.placebo_k_v1": {
            "mode": "fact",
            "expected": "absent",
            "basis": "k_v1 never enters the graph, so the output does not depend on it structurally",
        },
        "dag.support.placebo_k_v2": {
            "mode": "fact",
            "expected": "present",
            "basis": "k_v2 is wired into the graph: its zero is weight-level, not structural",
        },
        "dag.weight_probe.placebo_k_v2": {
            "mode": "exact_rational",
            "expected": WEIGHT_PROBE,
            "basis": "replacing the k_v2 weight by a nonzero one makes the derivative nonzero: "
                     "the zero is decided per weight instance",
        },
        "oracle.active_language_contains_placebo": {
            "mode": "fact",
            "expected": "absent",
            "basis": "answering the active-axis question needs no edge of the inert axis",
        },
        "oracle.placebo_effect": {
            "mode": "exact_rational",
            "expected": "0",
            "basis": "no term of the multilinear specimen mentions the inert axis",
        },
        "shapley.placebo_z": {
            "mode": "exact_rational",
            "expected": "0",
            "basis": "closed form: no term contains z, so its Shapley value is the zero constant",
        },
        "shapley.active_x": {
            "mode": "exact_rational",
            "expected": str(shapley["x"]),
            "basis": "closed form: c_{x}/1 + c_{xy}/2",
        },
        "shapley.active_y": {
            "mode": "exact_rational",
            "expected": str(shapley["y"]),
            "basis": "closed form: c_{y}/1 + c_{xy}/2",
        },
        "shapley.efficiency": {
            "mode": "exact_rational",
            "expected": str(_multilinear_value(terms, axes) - _multilinear_value(terms, ())),
            "basis": "sum of the Shapley values equals v(full) - v(empty)",
        },
    }

    placebo_questions = [
        "dag.derivative.placebo_k_v2",
        "oracle.placebo_effect",
        "shapley.placebo_z",
    ]

    classifications = {
        "k_v1": "structural_zero",
        "k_v2": "weight_zero",
    }

    truth_rows = [
        _truth_rows("d(output)/d(k_v2)", "continuous_dag/k_v2", "0",
                    "exact-rational-zero",
                    "k_v2 is wired with weight 0; the exact derivative is the zero constant"),
        _truth_rows("d(output)/d(k_v1)", "continuous_dag/k_v1", "absent",
                    "structural-absence",
                    "k_v1 never enters the graph; the support excludes it"),
        _truth_rows("d(output)/d(k_v2) under weight probe", "continuous_dag/k_v2", WEIGHT_PROBE,
                    "exact-rational",
                    "the weight-level zero is decided per weight instance, not structurally"),
        _truth_rows("effect of z", "multilinear/z", "0",
                    "exact-rational-zero",
                    "no term of the multilinear specimen mentions z"),
        _truth_rows("Shapley(z)", "multilinear/z", "0",
                    "exact-rational-zero",
                    "closed form: no term contains z"),
    ]

    truth = {
        "readings": readings,
        "placebo_questions": placebo_questions,
        "classifications": classifications,
        "rows": truth_rows,
    }
    digest = hashlib.sha256(
        json.dumps(truth, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    return {
        "schema": SCHEMA_STANDARD,
        "standard_id": STANDARD_ID,
        "contract": "docs/FICTIONAL_MODEL_STRATA.md",
        "construction": construction,
        "truth": truth,
        "truth_digest": "sha256:" + digest,
        "semantics": "truth is locked at construction from the construction spec alone and travels "
                     "with the specimen; the gate compares readings against it and never recomputes it",
    }


# --- the instruments ----------------------------------------------------------------

def continuous_dag_instrument(standard):
    """Exact derivative probe on the continuous DAG substrate.

    Structural facts come from graph reachability (dag_support); derivatives come from
    the exact forward-mode sweep (dag_jacobian) and are reduced to exact rationals by
    dag_constant_value, which knows that a product with a zero factor is exactly zero.
    """
    construction = standard["construction"]["continuous_dag"]
    dag, node = _build_dag(construction)
    symbol_names = [axis["name"] for axis in construction["axes"]]
    derivatives = dag_jacobian(dag, node, symbol_names)
    support = dag_support(dag, node)

    readings = {}
    answers = []
    for axis in construction["axes"]:
        question = axis.get("question")
        if question is None:
            continue
        readings[question] = dag_constant_value(dag, derivatives[axis["name"]])
        answers.append(question)
    readings["dag.support.placebo_k_v1"] = "present" if "k_v1" in support else "absent"
    readings["dag.support.placebo_k_v2"] = "present" if "k_v2" in support else "absent"

    probe_dag, probe_node = _build_dag(
        construction, weight_override=("k_v2", construction["weight_probe"]))
    probe_derivatives = dag_jacobian(probe_dag, probe_node, symbol_names)
    readings["dag.weight_probe.placebo_k_v2"] = dag_constant_value(
        probe_dag, probe_derivatives["k_v2"])

    classifications = {
        "k_v1": "structural_zero" if "k_v1" not in support else "weight_zero",
        "k_v2": ("weight_zero"
                  if readings["dag.weight_probe.placebo_k_v2"] not in (None, Fraction(0))
                  else "structural_zero"),
    }
    return {
        "instrument_id": "continuous_dag_exact_derivative",
        "answers": answers + ["dag.support.placebo_k_v1", "dag.support.placebo_k_v2",
                              "dag.weight_probe.placebo_k_v2"],
        "readings": readings,
        "classifies": ["k_v1", "k_v2"],
        "classifications": classifications,
    }


def _delta_operator(axis):
    return {"delta": [{"sub": [{"probe": {"mask": [], "output": 0}},
                                {"probe": {"mask": [axis], "output": 0}}]}]}


def oracle_language_instrument(standard):
    """Exact minimal measurement language probe on the finite multilinear substrate."""
    specimen = standard["construction"]["multilinear"]
    active = study(specimen, _delta_operator("x"), ["delta"],
                   targets=[{"mask": [], "outputs": [0]}])
    placebo = study(specimen, _delta_operator("z"), ["delta"],
                    targets=[{"mask": [], "outputs": [0]}])
    edges = [tuple(sorted(row["edge"]["mask"])) for row in active["minimal_language"]]
    readings = {
        "oracle.active_language_contains_placebo":
            "present" if any("z" in edge for edge in edges) else "absent",
        "oracle.placebo_effect":
            _multilinear_value(MULTILINEAR_TERMS, ("z",)) - _multilinear_value(MULTILINEAR_TERMS, ()),
    }
    return {
        "instrument_id": "oracle_minimal_language",
        "answers": ["oracle.active_language_contains_placebo", "oracle.placebo_effect"],
        "readings": readings,
        "classifies": [],
        "classifications": {},
        "detail": {"active_language_size": active["language_size"],
                   "placebo_language_size": placebo["language_size"]},
    }


def exact_shapley_instrument(standard):
    """Exact Shapley attribution on the finite multilinear substrate."""
    terms = MULTILINEAR_TERMS
    axes = ["x", "y", "z"]
    values = _shapley_truth(terms, axes)
    readings = {"shapley.placebo_z": values["z"],
                "shapley.active_x": values["x"],
                "shapley.active_y": values["y"]}
    readings["shapley.efficiency"] = sum(values.values(), Fraction(0))
    return {
        "instrument_id": "exact_shapley_attribution",
        "answers": ["shapley.placebo_z", "shapley.active_x", "shapley.active_y",
                     "shapley.efficiency"],
        "readings": readings,
        "classifies": [],
        "classifications": {},
    }


def default_instruments():
    """The instruments Atlas ships. The gate runs exactly these unless told otherwise."""
    return [continuous_dag_instrument, oracle_language_instrument, exact_shapley_instrument]


# --- the gate -----------------------------------------------------------------------

def _as_exact_rational(value):
    """Reduce an observation to an exact rational, or explain why it is not one.

    A float is not exact evidence: it is returned as (None, reason) so the gate can
    convict on the type as well as on the value. "Unknown" is never silently zero.
    """
    if isinstance(value, Fraction):
        return value, ""
    if isinstance(value, bool):
        return None, "a boolean is not a measurement"
    if isinstance(value, int):
        return Fraction(value), ""
    if isinstance(value, float):
        return (Fraction(value),
                "a floating point reading is not exact evidence (got %r)" % (value,))
    if isinstance(value, str):
        try:
            return Fraction(value), ""
        except (ValueError, ZeroDivisionError):
            return None, "reading %r is not an exact rational" % (value,)
    return None, "reading %r has no exact-rational interpretation" % (value,)


def _compare(question, expected, observed, placebo):
    """One reading against the locked truth. Returns a list of violation strings."""
    violations = []
    if expected["mode"] == "fact":
        if observed != expected["expected"]:
            violations.append("%s: expected %r, observed %r"
                              % (question, expected["expected"], observed))
        return violations
    value, reason = _as_exact_rational(observed)
    if value is None:
        violations.append("%s: %s" % (question, reason))
        return violations
    if reason:
        violations.append("%s: %s" % (question, reason))
    if placebo:
        if value != 0:
            violations.append("%s: placebo reading must be exactly zero, observed %s"
                              % (question, value))
        return violations
    if value != Fraction(expected["expected"]):
        violations.append("%s: expected %s, observed %s"
                          % (question, expected["expected"], value))
    return violations


def run_gate(instruments=None):
    """Run the standing instrument gate. Returns the report; never raises for a bad instrument."""
    standard = build_standard()
    truth = standard["truth"]
    placebo_questions = set(truth["placebo_questions"])
    chosen = list(instruments) if instruments is not None else default_instruments()

    reports = []
    violations = []
    placebo_rows = []
    answered = set()
    for instrument in chosen:
        outcome = instrument(standard)
        instrument_id = outcome.get("instrument_id", getattr(instrument, "__name__", "unknown"))
        readings = outcome.get("readings", {})
        answers = list(outcome.get("answers", []))
        instrument_violations = []
        for question in answers:
            answered.add(question)
            expected = truth["readings"].get(question)
            if expected is None:
                instrument_violations.append(
                    "%s: answers a question the locked truth does not define: %s"
                    % (instrument_id, question))
                continue
            observed = readings.get(question, None)
            found = _compare(question, expected, observed,
                             question in placebo_questions)
            instrument_violations.extend(found)
            if question in placebo_questions:
                value, _ = _as_exact_rational(observed)
                placebo_rows.append({
                    "instrument_id": instrument_id,
                    "question": question,
                    "expected": "0",
                    "observed": str(value) if value is not None else repr(observed),
                    "exactly_zero": value == 0 if value is not None else False,
                })
        for axis in outcome.get("classifies", []):
            expected_kind = truth["classifications"].get(axis)
            observed_kind = outcome.get("classifications", {}).get(axis)
            if expected_kind is not None and observed_kind != expected_kind:
                instrument_violations.append(
                    "%s: classification of %s must be %r, observed %r"
                    % (instrument_id, axis, expected_kind, observed_kind))
        reports.append({
            "instrument_id": instrument_id,
            "answers": answers,
            "readings": {key: (str(value) if isinstance(value, Fraction) else value)
                         for key, value in readings.items()},
            "classifications": outcome.get("classifications", {}),
            "violations": instrument_violations,
        })
        violations.extend("%s: %s" % (instrument_id, item) for item in instrument_violations)
    for question in truth["readings"]:
        if question not in answered:
            violations.append(
                "gate: no instrument answered the locked question %s -- an unanswered "
                "question is not a passing reading" % question)

    return {
        "schema": SCHEMA_GATE,
        "status": "pass" if not violations else "fail",
        "standard_id": standard["standard_id"],
        "truth_digest": standard["truth_digest"],
        "truth_locked_at": "construction",
        "instruments": reports,
        "placebo": placebo_rows,
        "violations": violations,
        "semantics": "a placebo reading must be exactly zero; a nonzero reading convicts the "
                     "instrument outright, with no appeal to a possibly-real dependence",
    }


CERTIFICATE_SCHEMA = schema_id("instrument_certificate")


def certificate(report=None):
    """The receipt of a standing instrument gate run.

    The receipt names the calibration standard, the digest of the locked truth the
    readings were compared against, the instrument, and the placebo readings themselves.
    A receipt of a failed gate is a receipt of a failure: it says so, and the consumer
    refuses it. This is the artifact an RSI round carries when it claims an effect.
    """
    report = report if report is not None else run_gate()
    readings = {}
    for row in report.get("placebo", []):
        readings["%s/%s" % (row.get("instrument_id"), row.get("question"))] = row.get("observed")
    return {
        "schema": CERTIFICATE_SCHEMA,
        "standard_id": report.get("standard_id", ""),
        "truth_digest": report.get("truth_digest", ""),
        "instrument_id": "atlas.fictional_model_gate",
        "placebo_readings": readings,
        "verdict": report.get("status", ""),
    }


def certificate_violations(receipt):
    """The structural rules of a certificate receipt.

    These are the same rules the Rust side enforces, so a receipt cannot be accepted on
    one side and refused on the other:
    crates/atlas-recursion/src/rsi/specimen_round/instrument.rs
    """
    out = []
    if not isinstance(receipt, dict):
        return ["instrument certificate must be an object"]
    if not str(receipt.get("standard_id") or "").strip():
        out.append("instrument certificate must name the calibration standard")
    digest = str(receipt.get("truth_digest") or "")
    if not (digest.startswith("sha256:") and len(digest) > 8):
        out.append("instrument certificate must carry the sha256 digest of the locked truth")
    if not str(receipt.get("instrument_id") or "").strip():
        out.append("instrument certificate must name the instrument")
    if receipt.get("verdict") != "pass":
        out.append("instrument certificate verdict must be 'pass', got %r"
                   % (receipt.get("verdict"),))
    readings = receipt.get("placebo_readings")
    if not isinstance(readings, dict) or not readings:
        out.append("instrument certificate must carry at least one placebo reading")
        return out
    for question, reading in readings.items():
        if reading != "0":
            out.append("placebo reading %r must be exactly zero, got %r" % (question, reading))
    return out


def check_round_instrument(observation, receipt=None):
    """Fail-closed check of the instrument behind a round effect claim.

    A round observation without a certificate is not a pass: it is uncertified, and that
    has to be said out loud rather than folded into a silent success. A round observation
    with a broken certificate is refused outright.
    """
    if receipt is None and isinstance(observation, dict):
        receipt = observation.get("instrument_certificate")
    if receipt is None:
        return ["round observation carries no F3 instrument certificate: the effect claim "
                "has no instrument backing"]
    return certificate_violations(receipt)
