"""Absent measurements must not be read as zero on the specimen side.

Six call sites used to fold "nothing was measured" into "measured zero":

  * active.magnitude on an empty readout vector (and therefore active.error);
  * replay.verify when the experiment carries no measured readout at all;
  * neural_collapse NC2 symmetry error when there is no class pair to measure;
  * superposition max_abs_cosine when no pair of active features is comparable;
  * superposition dead_max_norm_sq when the specimen has no dead feature;
  * induction_heads copy_logit_margin when the vocabulary has no other token.

Each of them now says "unknown" or refuses, and the consumers have to cope with
that instead of reading a fabricated zero.

The specimen package publishes a zero only when that zero is the mathematical
value of the quantity for the zero or empty object: the degree of the zero
polynomial, the scale of the zero matrix, the spectral norm of the zero
operator, the max-abs of an all-zero row.  Every other empty case is a named
missing state -- None plus a status and a reason -- and never a number.

Two registries pin that rule.  ALLOWED_DEFAULT_ZERO_SITES holds the bare
max/min(..., default=0) fallbacks; it is empty, so no bare zero fallback may
appear anywhere in the package.  DEFINITIONAL_ZERO_SITES pins the definitional
zeros by the named constant that carries each of them.
"""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas_runtime.specimens import active, replay
from atlas_runtime.specimens.distribution_compare import compare_distributions
from atlas_runtime.specimens.papers import _linalg, certifiability_collapse, llm_mechanisms
from atlas_runtime.specimens.papers.certifiability_collapse import neural_collapse
from atlas_runtime.specimens.papers.llm_geometry import superposition
from atlas_runtime.specimens.papers.llm_mechanisms import induction_heads, llm_int8

# Bare zero-fallback call sites (max/min(..., default=0)) that the specimen
# package is allowed to contain.  The set is empty: a zero that is not the
# mathematical value of the quantity must not be published, so every such
# fallback is either a named missing state or a pinned definitional constant.
ALLOWED_DEFAULT_ZERO_SITES = {}

# The definitional zeros, pinned by (file, constant name) -> (value the
# constant must carry, number of fallback sites it must serve).
DEFINITIONAL_ZERO_SITES = {
    ("operators.py", "DEGREE_OF_ZERO_POLYNOMIAL"): (0, 1),
    ("polynomial.py", "DEGREE_OF_ZERO_POLYNOMIAL"): (0, 1),
    ("_linalg.py", "SCALE_OF_ZERO_MATRIX"): (0.0, 2),
    ("certifiability_collapse.py", "SPECTRAL_NORM_OF_ZERO_OPERATOR"): (0.0, 1),
    ("llm_mechanisms.py", "AMAX_OF_ZERO_ROW"): (0.0, 1),
}

DEFINITIONAL_ZERO_MODULES = {
    "operators.py": "atlas_runtime.specimens.operators",
    "polynomial.py": "atlas_runtime.specimens.polynomial",
    "_linalg.py": "atlas_runtime.specimens.papers._linalg",
    "certifiability_collapse.py": "atlas_runtime.specimens.papers.certifiability_collapse",
    "llm_mechanisms.py": "atlas_runtime.specimens.papers.llm_mechanisms",
}

#: Marker every definitional-zero constant carries in its definition comment.
DEFINITION_MARKER = "DEFINITION (not a fold)"

# Why each pinned constant carries the mathematical value of the quantity for
# the zero or empty object.
DEFINITIONAL_ZERO_REASONS = {
    ("operators.py", "DEGREE_OF_ZERO_POLYNOMIAL"):
        "the degree of the zero polynomial is zero by definition: the polynomial has no "
        "monomial at all, and the maximum over an empty set of monomial lengths is defined "
        "to be zero for the zero object -- a property of the object, not an absent measurement",
    ("polynomial.py", "DEGREE_OF_ZERO_POLYNOMIAL"):
        "the degree of the zero polynomial is zero by definition: the polynomial has no "
        "monomial at all, and the maximum over an empty set of monomial degrees is defined "
        "to be zero for the zero object -- a property of the object, not an absent measurement",
    ("_linalg.py", "SCALE_OF_ZERO_MATRIX"):
        "the scale of the zero matrix is zero by definition: the matrix has no entry of "
        "larger magnitude, so an empty (or all-zero) entry set yields the zero operator's "
        "own scale; the pivot threshold it feeds is a relative tolerance, not a measurement",
    ("certifiability_collapse.py", "SPECTRAL_NORM_OF_ZERO_OPERATOR"):
        "the spectral norm of the zero operator is zero by definition: it has no eigenvalue "
        "of larger magnitude, so an empty eigenvalue list carries a defined value",
    ("llm_mechanisms.py", "AMAX_OF_ZERO_ROW"):
        "the max-abs of an all-zero row is zero by definition: the row is the zero vector, "
        "and the code then quantizes that row to zeros; an empty row is refused upstream",
}

# W30: the two default=0 sites of llm_posttrain_norm_erasure.py are gone from the
# **code** (after the W21 split they live in
# atlas_runtime/posttrain_norm_erasure_{leace,sae}.py, and both were changed to an
# explicit "unknown" instead of 0), so their registry entries are withdrawn too:
# the expected set only registers default=0 sites that still **exist**, and
# withdrawing an entry makes this gate stricter, never looser. The two files are
# now guarded by tests/test_posttrain_norm_erasure_unknown_folds.py (the
# atlas_runtime/specimens/** scan of this gate cannot see them after the split).


def test_an_empty_readout_has_no_magnitude_instead_of_zero():
    with pytest.raises(ValueError, match="unknown, not zero"):
        active.magnitude([])
    with pytest.raises(ValueError, match="unknown, not zero"):
        active.error((), ())


def test_a_measured_readout_still_reports_its_magnitude():
    assert active.magnitude([0.0, -3.0, 1.5]) == 3.0
    assert active.error((1.0, 2.0), (1.0, 2.5)) == 0.5


def test_replay_without_any_readout_reports_unknown_not_consistent(monkeypatch):
    class _Loaded:
        def forward(self, inputs):
            return (0.0,)

        def close(self):
            return None

    monkeypatch.setattr(replay.adapters, "load", lambda path, device=None: _Loaded())
    report = replay.verify("unused", {"axes": ["x"], "trials": [], "tolerance": 1e-6})
    assert report["fitting_readouts"] == 0
    assert report["frozen_forecasts"] == 0
    assert report["max_readout_error"] is None
    assert report["consistent"] is None


def test_replay_with_a_readout_still_verdicts(monkeypatch):
    class _Loaded:
        def forward(self, inputs):
            return (0.25,)

        def close(self):
            return None

    monkeypatch.setattr(replay.adapters, "load", lambda path, device=None: _Loaded())
    report = replay.verify("unused", {
        "axes": ["x"],
        "trials": [{"levels": [1.0], "observed": [0.25]}],
        "tolerance": 1e-6,
    })
    assert report["fitting_readouts"] == 1
    assert report["max_readout_error"] == 0.0
    assert report["consistent"] is True


def test_a_specimen_without_dead_features_has_no_dead_feature_norm():
    report = superposition({"n_features": 4, "hidden_dim": 2, "sparsity": 0.8, "steps": 20, "seed": 3})
    assert report["dead_max_norm_sq"] is None


def test_a_dead_feature_is_still_measured_when_it_exists():
    report = superposition({
        "n_features": 4, "hidden_dim": 2, "sparsity": 0.8, "steps": 20, "seed": 3,
        "dead_features": [3],
    })
    assert isinstance(report["dead_max_norm_sq"], float)


def test_a_specimen_with_no_active_pair_has_no_interference_to_report():
    report = superposition({
        "n_features": 2, "hidden_dim": 2, "sparsity": 0.5, "steps": 10, "seed": 3,
        "dead_features": [0, 1],
    })
    assert report["max_abs_cosine"] is None


def test_neural_collapse_needs_two_classes_to_measure_etf_symmetry():
    with pytest.raises(ValueError, match="at least two classes"):
        neural_collapse({"features": [[1.0, 0.0]], "labels": [0], "weights": [[1.0, 0.0]]})


def test_a_one_token_vocabulary_has_no_other_token_to_compare_against():
    report = induction_heads({"tokens": [0, 0, 0], "vocab_size": 1, "target_token": 0})
    assert report["copy_logit_margin"] is None


def test_a_step_with_too_few_samples_publishes_no_distribution_statistic():
    # One observation per repetition: the KS statistic, its p-value and the
    # energy distance do not exist for such samples, so no value is published
    # for them and the step carries a named missing state instead.
    report = compare_distributions([np.array([1.0, 2.0, 3.0]), np.array([1.5, 2.5, 3.5])])
    assert report["per_step"]
    for step in report["per_step"]:
        assert step["ks_statistic"] is None
        assert step["ks_pvalue"] is None
        assert step["energy_distance"] is None
        assert step["status"] == "undetermined"
        assert step["reason"] == "insufficient_samples_for_distribution_test"
    assert report["corrected_pvalue"] is None
    assert report["corrected_pvalue_reason"] == "insufficient_samples_for_distribution_test"
    assert report["verdict"] == "undetermined"


def test_an_empty_repetition_publishes_no_max_abs_difference():
    report = compare_distributions([np.zeros((0, 3)), np.zeros((0, 3))])
    assert report["max_abs_diff"] is None
    assert report["max_abs_diff_reason"] == "empty_repetition_carries_no_measurable_difference"
    assert report["verdict"] == "undetermined"


def test_a_lipschitz_certificate_without_an_affine_envelope_is_undetermined(monkeypatch):
    # An envelope with no output radius bounds nothing, so the certificate
    # cannot be evaluated: it carries a named missing state, not a zero bound.
    monkeypatch.setattr(certifiability_collapse, "_affine_box_radius", lambda *args, **kwargs: [])
    result = certifiability_collapse.lipschitz_margin({
        "layers": [[[1.0, 0.0], [0.0, 1.0]]],
        "x": [0.5, -0.2],
        "eps": 0.1,
        "activation": "relu",
    })
    assert result["status"] == "undetermined"
    assert result["reason"] == "no_affine_box_radius_to_bound_the_shift"
    assert result["affine_box_radii"] == []
    assert result["affine_l2_bound"] is None
    assert result["tightening_ratio_affine_over_spectral"] is None
    assert result["empirical_max_linf_shift"] is None
    assert result["empirical_max_l2_shift"] is None


def test_an_int8_audit_without_batch_rows_is_undetermined(monkeypatch):
    # No batch row means no measurement at all, so the audit carries a named
    # missing state instead of a zero error reading.
    real_validate = _linalg.validate_matrix

    def _lax(raw, name="X"):
        if raw is None or (isinstance(raw, (list, tuple)) and not raw):
            return []
        return real_validate(raw, name)

    monkeypatch.setattr(llm_mechanisms, "validate_matrix", _lax)
    result = llm_int8({"X": [], "W": [[1.0, 2.0]]})
    assert result["status"] == "undetermined"
    assert result["reason"] == "no_batch_row_to_compare"
    assert result["outlier_columns"] is None
    assert result["mean_mse"] is None
    assert result["worst_row_error"] is None
    assert result["argmax_flip_count"] is None
    assert result["argmax_flip_rate"] is None


def test_no_bare_zero_fallback_survives_in_the_specimen_package():
    package = Path(active.__file__).resolve().parent
    pattern = re.compile(r"default\s*=\s*0(\.0)?\b")
    found = set()
    for path in sorted(package.rglob("*.py")):
        if "tests" in path.parts:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if pattern.search(line):
                found.add((path.name, line.strip()))
    assert found == set(ALLOWED_DEFAULT_ZERO_SITES)


def test_the_definitional_zeros_are_pinned_to_their_named_constants():
    assert set(DEFINITIONAL_ZERO_REASONS) == set(DEFINITIONAL_ZERO_SITES)
    total = 0
    for (file_name, constant), (value, sites) in sorted(DEFINITIONAL_ZERO_SITES.items()):
        module = importlib.import_module(DEFINITIONAL_ZERO_MODULES[file_name])
        assert hasattr(module, constant), (
            "%s lost its definitional constant %s" % (file_name, constant))
        assert getattr(module, constant) == value, (
            "%s.%s must carry the value the registry pins" % (file_name, constant))
        source = Path(module.__file__).read_text(encoding="utf-8")
        found = len(re.findall(r"default\s*=\s*%s\b" % constant, source))
        assert found == sites, (
            "%s must use %s at exactly %d site(s), found %d"
            % (file_name, constant, sites, found))
        total += found
        lines = source.splitlines()
        index = next(i for i, line in enumerate(lines) if line.startswith(constant + " ="))
        window = "\n".join(lines[max(0, index - 6):index])
        assert DEFINITION_MARKER in window, (
            "%s.%s must state in the code that its zero is a definition"
            % (file_name, constant))
    assert total == 6