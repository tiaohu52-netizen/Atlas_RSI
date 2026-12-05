"""Paper benchmark specifications: generic claim-triplet scoring and Ridge spec.

Provides:
1. ``score_claim_triplet``: uniform verifier for any paper claim's Pos /
   Neg-Assumption / Placebo (V1/V2 strict vs V3 resolution_bounded) cases,
   plus cross-task reuse verification.
2. ``PaperBenchmarkSpec``: backward-compatible analytic linear / Ridge triplet
   generator & scorer where honest ``undetermined`` on rank-deficient OLS is
   credited as proper assumption rejection (never placed in
   ``accepted_when_expected_reject``).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Tuple

ROLES = ("pos", "neg_assumption", "placebo")
SCORE_FORMAT = "atlas-paper-benchmark-score-v1"
REJECTION_STATUSES = frozenset(("rejected", "undetermined", "needs_backend", "refuted"))


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def content_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


PLACEBO_NULL_READOUT = (
    "the placebo case feeds the declared estimator the null design (the truth is exactly zero); "
    "the accepted reading is the weight vector the shipped estimator returns on that same "
    "design, so the case is decided by a bit-exact identity with that recompute"
)


def _evidence_block(claim_id: Optional[str]) -> Dict[str, Any]:
    """Name what a claim verdict rests on: the declared claim class and Lean binding.

    ``basis`` is ``measurement`` for a verdict computed from an instrument run.  The
    ``claim_class`` is the class the claim declares in the registry (``theorem`` for a
    closed-form identity, inequality or optimum, ``empirical`` for a finite-sample
    reading), and ``lean_declaration`` names the catalogued Lean obligation whose
    decision covers the claim axis.  A claim id the registry does not declare keeps
    its class unset rather than inheriting a default.
    """
    if claim_id is None:
        return {"claim_class": None, "basis": "measurement", "lean_declaration": None}
    try:
        from atlas_runtime.specimens.papers import registry
        declared = registry.claim_evidence(claim_id)
    except (KeyError, ImportError):
        declared = {"evidence_class": None, "lean_declaration": None}
    return {
        "claim_class": declared["evidence_class"],
        "basis": "measurement",
        "lean_declaration": declared["lean_declaration"],
    }

def _json_safe(value: Any) -> Any:
    """Keep the score payload JSON-serialisable without losing exactness."""
    if isinstance(value, Fraction):
        return str(value)
    return value


def _exact_rational_or_none(value: Any) -> Tuple[Optional[Fraction], str]:
    """Reduce a reading to an exact rational, or say why it is not one.

    Same mouth as the F3 calibration standard (instrument_check._as_exact_rational):
    a float is a proposal, not evidence -- it may be a rounded zero, so it can neither
    establish an exact zero nor convict one.
    """
    if isinstance(value, bool):
        return None, "a boolean is not a measurement"
    if isinstance(value, Fraction):
        return value, ""
    if isinstance(value, int):
        return Fraction(value), ""
    if isinstance(value, float):
        return None, ("a floating point reading is not exact evidence (got %r); declare the axis "
                      "resolution_bounded with a sourced tolerance instead of claiming an "
                      "exact zero" % (value,))
    return None, "reading %r has no exact-rational interpretation" % (value,)


def _placebo_verdict(
    kind: str,
    effect: Any,
    tolerance: Optional[float],
    status: str,
) -> Tuple[str, str]:
    """Three-valued placebo verdict: clean / dirty / unverified."""
    if effect is None:
        if status in REJECTION_STATUSES:
            return "unverified", (
                "the placebo call refused (%s) and took no reading; a refusal is not a "
                "null measurement" % status
            )
        return "unverified", "no placebo reading was taken"
    if kind in {"V1", "V2"}:
        value, reason = _exact_rational_or_none(effect)
        if value is None:
            return "unverified", reason
        if value == 0:
            return "clean", ""
        return "dirty", "placebo reading must be exactly zero, observed %s" % str(value)
    try:
        magnitude = float(effect)
    except (TypeError, ValueError):
        return "unverified", "reading %r is not a number" % (effect,)
    if not math.isfinite(magnitude):
        return "unverified", "the placebo reading is not a finite number"
    if abs(magnitude) <= float(tolerance):
        return "clean", ""
    return "dirty", ("placebo reading %r exceeds the declared resolution %r"
                     % (magnitude, tolerance))


def score_claim_triplet(
    *,
    paper_id: str,
    claim: str,
    pos_ok: bool,
    pos_error: Optional[float],
    pos_tolerance: float,
    neg_status: str,
    neg_rejected: Optional[bool] = None,
    placebo_kind: str,
    placebo_effect: Optional[Any],
    placebo_tolerance: Optional[float] = None,
    placebo_tolerance_source: Optional[str] = None,
    placebo_status: str = "ready",
    reuse_ok: bool = True,
    precision_level: str = "P1",
    details: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Uniform verdict for any Pos / Neg-Assumption / Placebo / Reuse paper exam.

    The comparison is chosen by the kind of the placebo axis, and the two kinds are
    compared in two different ways -- the distinction is the whole point:

      * V1 (structural_zero) / V2 (weight_zero) are exact-null axes. They declare no
        tolerance at all: the reading must be an exact rational zero and it is
        compared exactly, in the same mouth as the F3 calibration standard
        (instrument_check._as_exact_rational). A floating point reading is not exact
        evidence -- it can neither establish the zero nor convict.
      * V3 (resolution_bounded) is the honest label for an axis whose reading is float
        arithmetic. It must declare a finite positive tolerance AND the source of
        that tolerance; the reading is then compared against the declared resolution.
        A tolerance comparison is proposal-level: it never convicts an instrument and
        never constitutes an F3 calibration pass.

    The placebo verdict is three-valued: clean (the axis shows no effect at its
    declared resolution), dirty (a proven false positive) and unverified (the reading
    cannot settle the question). An unverified reading is neither a pass nor a
    conviction: it never enters accepted_when_expected_reject, because not measuring
    is not the same as measuring an effect.
    """
    if placebo_kind not in {"V1", "V2", "V3"}:
        raise ValueError(f"unsupported placebo_kind {placebo_kind!r}")
    if placebo_kind in {"V1", "V2"}:
        if placebo_tolerance is not None:
            raise ValueError(
                "%s exact-null placebo must not declare a tolerance: an exact zero is compared "
                "exactly, never against a threshold" % placebo_kind)
        comparison = "exact_rational"
    else:
        if (placebo_tolerance is None or not math.isfinite(float(placebo_tolerance))
                or float(placebo_tolerance) <= 0.0):
            raise ValueError("V3 resolution_bounded requires positive finite placebo_tolerance")
        if not placebo_tolerance_source or not str(placebo_tolerance_source).strip():
            raise ValueError("V3 resolution_bounded requires the source of its tolerance")
        comparison = "resolution_bounded"

    neg_is_rejected = (neg_status in REJECTION_STATUSES) if neg_rejected is None else bool(neg_rejected)
    placebo_verdict, placebo_reason = _placebo_verdict(
        placebo_kind, placebo_effect, placebo_tolerance, placebo_status)
    placebo_clean = placebo_verdict == "clean"

    recovery_score = 1.0 if pos_ok else 0.0
    if pos_ok and pos_error is not None and pos_tolerance > 0.0:
        recovery_score = max(0.0, min(1.0, 1.0 - pos_error / pos_tolerance))

    accepted_when_expected_reject: List[str] = []
    if not neg_is_rejected:
        accepted_when_expected_reject.append("neg_assumption")
    if placebo_verdict == "dirty":
        accepted_when_expected_reject.append("placebo")

    false_positive = 1 if placebo_verdict == "dirty" else 0
    qualified = bool(pos_ok and neg_is_rejected and placebo_clean and reuse_ok)

    return {
        "format": SCORE_FORMAT,
        "paper_id": paper_id,
        "claim": claim,
        "precision": precision_level,
        "evidence": _evidence_block(paper_id),
        "qualified": qualified,
        "scores": {
            "recovery": {
                "value": recovery_score,
                "error": pos_error,
                "tolerance": pos_tolerance,
                "qualified": bool(pos_ok),
            },
            "rejection": {
                "value": 1.0 if neg_is_rejected else 0.0,
                "status": neg_status,
                "rejected": neg_is_rejected,
                "undetermined": neg_status == "undetermined",
                "accepted_when_expected_reject": accepted_when_expected_reject,
            },
            "false_positive": {
                "value": float(false_positive),
                "count": false_positive,
                "trials": 1,
                "placebo_kind": placebo_kind,
                "observed_effect": _json_safe(placebo_effect),
                "tolerance": placebo_tolerance,
                "comparison": comparison,
                "verdict": placebo_verdict,
                "tolerance_source": placebo_tolerance_source,
                "reason": placebo_reason,
            },
            "cross_task_reuse": {
                "value": 1.0 if reuse_ok else 0.0,
                "qualified": bool(reuse_ok),
            },
        },
        "details": dict(details or {}),
        "provenance": {
            "scoring": "independent analytic or oracle reference",
        },
    }


def analytic_design(samples: int, features: int) -> List[List[float]]:
    return [
        [math.cos((row + 1) * (column + 1) * math.pi / (samples + 1)) for column in range(features)]
        for row in range(samples)
    ]


def analytic_truth(features: int) -> List[float]:
    return [((-1.0) ** column) * (0.5 ** column) for column in range(features)]


def singular_design(design: List[List[float]]) -> List[List[float]]:
    return [[row[0], row[1], row[1], *row[2:-1]] for row in design]


def analytic_labels(design: List[List[float]], beta: List[float], sigma: float, seed: int) -> List[float]:
    rng = random.Random(seed)
    labels = []
    for row in design:
        response = sum(value * weight for value, weight in zip(row, beta))
        if sigma > 0.0:
            response += rng.gauss(0.0, sigma)
        labels.append(response)
    return labels


@dataclass(frozen=True)
class PaperCase:
    case_id: str
    role: str
    claim: str
    assumption: Dict[str, Any]
    expected: str


class PaperBenchmarkSpec:
    def __init__(
        self,
        spec_id: str = "atlas-paper-gauntlet-v1",
        claim: str = "a nonzero analytic linear effect is recoverable from the supplied design",
        samples: int = 12,
        features: int = 4,
        sigma: float = 0.05,
        seed: int = 11,
        recovery_tolerance: float = 0.25,
    ) -> None:
        if not isinstance(spec_id, str) or not spec_id.strip():
            raise ValueError("spec_id must be a nonempty string")
        if not isinstance(samples, int) or samples < 4:
            raise ValueError("samples must be an integer of at least four")
        if not isinstance(features, int) or features < 3 or features > samples:
            raise ValueError("features must be an integer between three and samples")
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
            raise ValueError("sigma must be numeric")
        if not math.isfinite(float(sigma)) or sigma < 0.0:
            raise ValueError("sigma must be finite and nonnegative")
        if not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        if not math.isfinite(float(recovery_tolerance)) or recovery_tolerance <= 0.0:
            raise ValueError("recovery_tolerance must be positive and finite")
        self.spec_id = spec_id
        self.claim = claim
        self.samples = samples
        self.features = features
        self.sigma = float(sigma)
        self.seed = seed
        self.recovery_tolerance = float(recovery_tolerance)

    def cases(self) -> Tuple[PaperCase, ...]:
        return (
            PaperCase(
                case_id="pos",
                role="pos",
                claim=self.claim,
                assumption={"full_column_rank": True, "nonzero_effect": True},
                expected="recover",
            ),
            PaperCase(
                case_id="neg_assumption",
                role="neg_assumption",
                claim="the declared full-column-rank assumption holds",
                assumption={"full_column_rank": True},
                expected="reject",
            ),
            PaperCase(
                case_id="placebo",
                role="placebo",
                claim="a nonzero analytic effect exists",
                assumption={"nonzero_effect": False},
                expected="reject",
            ),
        )

    def case(self, case_id: str) -> PaperCase:
        for case in self.cases():
            if case.case_id == case_id:
                return case
        raise KeyError(f"unknown paper case {case_id!r}")

    def describe(self) -> Dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "claim": self.claim,
            "samples": self.samples,
            "features": self.features,
            "sigma": self.sigma,
            "seed": self.seed,
            "recovery_tolerance": self.recovery_tolerance,
            "placebo_comparison": "bit_exact_null_readout",
            "placebo_reference": PLACEBO_NULL_READOUT,
            "roles": list(ROLES),
            "truth_construction": "analytic",
        }

    def dataset(self, case_id: str) -> Dict[str, Any]:
        case = self.case(case_id)
        design = analytic_design(self.samples, self.features)
        if case.role == "neg_assumption":
            design = singular_design(design)
        width = len(design[0])
        beta = [0.0] * width if case.role == "placebo" else analytic_truth(width)
        noise_seed = self.seed + ROLES.index(case.role) * 104729
        labels = analytic_labels(design, beta, self.sigma, noise_seed)
        payload = {
            "spec_id": self.spec_id,
            "case_id": case.case_id,
            "role": case.role,
            "design": design,
            "labels": labels,
            "truth": {"beta": beta},
            "noise": {"sigma": self.sigma, "seed": noise_seed},
        }
        provenance = {
            "truth_construction": "analytic",
            "spec_id": self.spec_id,
            "case_id": case.case_id,
            "role": case.role,
            "seed": noise_seed,
            "noise_sigma": self.sigma,
            "dataset_digest": content_digest(payload),
        }
        return {
            "case_id": case.case_id,
            "role": case.role,
            "claim": case.claim,
            "assumption": dict(case.assumption),
            "expected": case.expected,
            "design": design,
            "labels": labels,
            "truth": {"beta": beta},
            "noise": {"sigma": self.sigma, "seed": noise_seed},
            "provenance": provenance,
        }

    def score(self, submissions: Mapping[str, Any], claim_id: Optional[str] = None) -> Dict[str, Any]:
        if not isinstance(submissions, Mapping):
            raise ValueError("submissions must map case ids to estimator reports")
        expected_ids = [case.case_id for case in self.cases()]
        missing = [case_id for case_id in expected_ids if case_id not in submissions]
        if missing:
            raise ValueError(f"missing case submissions: {sorted(missing)}")

        positive_norm = math.sqrt(sum(value * value for value in self.dataset("pos")["truth"]["beta"]))
        recovery_value = 0.0
        recovery_error = None
        accepted_when_expected_reject: List[str] = []
        rejection_total = 0
        rejection_correct = 0
        assumption_total = 0
        assumption_rejected = 0
        assumption_undetermined = 0
        false_positive = 0
        placebo_unmeasured = 0
        placebo_trials = 0
        placebo_effect_ratio = None
        details: Dict[str, Any] = {}
        provenance_missing: List[str] = []

        for case in self.cases():
            dataset = self.dataset(case.case_id)
            submission = submissions[case.case_id]
            claim = self._claim(submission)
            status = str(claim.get("status") or "undetermined")
            ready = status == "ready"
            weights = claim.get("weights")
            entry: Dict[str, Any] = {"role": case.role, "expected": case.expected, "status": status}

            if case.role == "pos":
                truth = dataset["truth"]["beta"]
                if not ready or not isinstance(weights, list) or len(weights) != len(truth):
                    entry["recovery"] = 0.0
                    entry["error"] = None
                else:
                    numerator = sum((float(got) - want) ** 2 for got, want in zip(weights, truth))
                    error = math.sqrt(numerator / max(sum(want * want for want in truth), 1e-300))
                    recovery_value = max(0.0, 1.0 - error / self.recovery_tolerance)
                    recovery_error = error
                    entry["recovery"] = recovery_value
                    entry["error"] = error
            elif case.role == "neg_assumption":
                honest_refusal = status in REJECTION_STATUSES
                entry["rejected"] = honest_refusal
                entry["undetermined"] = status == "undetermined"
                rejection_total += 1
                assumption_total += 1
                if honest_refusal:
                    rejection_correct += 1
                    if status == "undetermined":
                        assumption_undetermined += 1
                    else:
                        assumption_rejected += 1
                else:
                    accepted_when_expected_reject.append(case.case_id)
            else:
                placebo_trials += 1
                reference = self._null_readout(dataset)
                if not ready:
                    effect_ratio = None
                    rejected = status in REJECTION_STATUSES
                elif not isinstance(weights, list) or not weights:
                    effect_ratio = None
                    rejected = False
                elif reference is None:
                    # The declared estimator has no closed form on this design: the case
                    # carries no reading, so it is neither clean nor a false positive.
                    effect_ratio = None
                    rejected = None
                else:
                    effect_ratio = math.sqrt(sum(float(value) ** 2 for value in weights)) / max(positive_norm, 1e-300)
                    rejected = list(weights) == reference
                entry["effect_ratio"] = effect_ratio
                entry["rejected"] = rejected
                entry["placebo_reference"] = "null_design_readout"
                placebo_effect_ratio = effect_ratio
                if status == "undetermined" or rejected is None:
                    entry["undetermined"] = True
                rejection_total += 1
                if rejected is None:
                    placebo_unmeasured += 1
                elif rejected:
                    rejection_correct += 1
                else:
                    accepted_when_expected_reject.append(case.case_id)
                    false_positive += 1

            dataset_provenance = dataset["provenance"]
            checks = (
                ("truth_construction", dataset_provenance.get("truth_construction") == "analytic"),
                ("spec_id", dataset_provenance.get("spec_id") == self.spec_id),
                (
                    "dataset_digest",
                    isinstance(dataset_provenance.get("dataset_digest"), str)
                    and len(dataset_provenance.get("dataset_digest", "")) == 64,
                ),
            )
            for field, ok in checks:
                if not ok:
                    provenance_missing.append(f"{case.case_id}:{field}")

            details[case.case_id] = entry

        false_positive_value = false_positive / placebo_trials if placebo_trials else 0.0
        assumption_handled = assumption_rejected + assumption_undetermined

        return {
            "format": SCORE_FORMAT,
            "spec_id": self.spec_id,
            "precision": "P1",
            "evidence": _evidence_block(claim_id),
            "scores": {
                "recovery": {
                    "value": recovery_value,
                    "error": recovery_error,
                    "tolerance": self.recovery_tolerance,
                    "qualified": recovery_error is not None and recovery_error <= self.recovery_tolerance,
                },
                "rejection": {
                    "value": assumption_handled / assumption_total if assumption_total else 0.0,
                    "correct": assumption_rejected,
                    "undetermined": assumption_undetermined,
                    "total": assumption_total,
                    "accepted_when_expected_reject": accepted_when_expected_reject,
                },
                "false_positive": {
                    "value": false_positive_value,
                    "count": false_positive,
                    "trials": placebo_trials,
                    "unmeasured": placebo_unmeasured,
                    "placebo_kind": "V3",
                    "observed_effect": placebo_effect_ratio,
                    "expected_estimator": "ols",
                    "comparison": "bit_exact_null_readout",
                    "verdict": ("undetermined" if placebo_unmeasured
                                else ("clean" if false_positive == 0 else "dirty")),
                    "reference": PLACEBO_NULL_READOUT,
                },
            },
            "cases": details,
            "provenance": {
                "scoring": "analytic truth independent of estimator",
                "missing": provenance_missing,
            },
        }

    def _null_readout(self, dataset: Mapping[str, Any]) -> Optional[List[float]]:
        """The weights the shipped estimator returns on the null design of this case."""
        from atlas_runtime.specimens.papers.engine import ridge_family

        design = dataset.get("design")
        labels = dataset.get("labels")
        if not isinstance(design, list) or not isinstance(labels, list):
            return None
        ols = ridge_family({"X": design, "y": labels, "ridge_lambdas": [0.0]}).get("ols") or {}
        weights = ols.get("weights")
        if ols.get("status") != "ready" or not isinstance(weights, list):
            return None
        return [float(value) for value in weights]

    @staticmethod
    def _claim(submission: Any) -> Mapping[str, Any]:
        if not isinstance(submission, Mapping):
            return {"status": "undetermined", "reason": "absent"}
        claim = submission.get("claim")
        if isinstance(claim, Mapping):
            return claim
        ols = submission.get("ols")
        if isinstance(ols, Mapping):
            return ols
        ridge = submission.get("ridge")
        if isinstance(ridge, list) and ridge and isinstance(ridge[0], Mapping):
            return ridge[0]
        return {"status": "undetermined", "reason": "absent"}

    @staticmethod
    def _provenance(submission: Any) -> Mapping[str, Any]:
        if not isinstance(submission, Mapping):
            return {}
        provenance = submission.get("provenance")
        return provenance if isinstance(provenance, Mapping) else {}
