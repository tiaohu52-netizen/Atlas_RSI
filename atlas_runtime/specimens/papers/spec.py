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
from typing import Any, Dict, List, Mapping, Optional, Tuple

ROLES = ("pos", "neg_assumption", "placebo")
SCORE_FORMAT = "atlas-paper-benchmark-score-v1"
REJECTION_STATUSES = frozenset(("rejected", "undetermined", "needs_backend", "refuted"))


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def content_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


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
    placebo_effect: Optional[float],
    placebo_tolerance: float,
    placebo_status: str = "ready",
    reuse_ok: bool = True,
    precision_level: str = "P1",
    details: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Uniform verdict for any Pos / Neg-Assumption / Placebo / Reuse paper exam.

    Enforces V1/V2 strict near-zero placebo bounds vs V3 explicit resolution-bounded
    positive tolerances, and treats explicit non-ready verdicts (``rejected`` /
    ``undetermined`` / ``needs_backend`` / ``refuted``) as honest rejection of
    violated assumptions.
    """
    if placebo_kind not in {"V1", "V2", "V3"}:
        raise ValueError(f"unsupported placebo_kind {placebo_kind!r}")
    if placebo_kind in {"V1", "V2"} and placebo_tolerance > 1e-3:
        raise ValueError(f"{placebo_kind} exact-null placebo requires tight tolerance (<= 1e-3), got {placebo_tolerance}")
    if placebo_kind == "V3" and (not math.isfinite(placebo_tolerance) or placebo_tolerance <= 0.0):
        raise ValueError("V3 resolution_bounded requires positive finite placebo_tolerance")

    neg_is_rejected = (neg_status in REJECTION_STATUSES) if neg_rejected is None else bool(neg_rejected)
    if placebo_status in REJECTION_STATUSES:
        placebo_clean = True
    elif placebo_effect is None:
        placebo_clean = False
    else:
        placebo_clean = abs(placebo_effect) <= placebo_tolerance

    recovery_score = 1.0 if pos_ok else 0.0
    if pos_ok and pos_error is not None and pos_tolerance > 0.0:
        recovery_score = max(0.0, min(1.0, 1.0 - pos_error / pos_tolerance))

    accepted_when_expected_reject: List[str] = []
    if not neg_is_rejected:
        accepted_when_expected_reject.append("neg_assumption")
    if not placebo_clean:
        accepted_when_expected_reject.append("placebo")

    false_positive = 0 if placebo_clean else 1
    qualified = bool(pos_ok and neg_is_rejected and placebo_clean and reuse_ok)

    return {
        "format": SCORE_FORMAT,
        "paper_id": paper_id,
        "claim": claim,
        "precision": precision_level,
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
                "observed_effect": placebo_effect,
                "tolerance": placebo_tolerance,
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
        placebo_effect_tolerance: float = 0.2,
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
        if not math.isfinite(float(placebo_effect_tolerance)) or placebo_effect_tolerance <= 0.0:
            raise ValueError("placebo_effect_tolerance must be positive and finite")
        self.spec_id = spec_id
        self.claim = claim
        self.samples = samples
        self.features = features
        self.sigma = float(sigma)
        self.seed = seed
        self.recovery_tolerance = float(recovery_tolerance)
        self.placebo_effect_tolerance = float(placebo_effect_tolerance)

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
            "placebo_effect_tolerance": self.placebo_effect_tolerance,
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

    def score(self, submissions: Mapping[str, Any]) -> Dict[str, Any]:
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
        placebo_trials = 0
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
                if ready and isinstance(weights, list) and weights:
                    effect_ratio = math.sqrt(sum(float(value) ** 2 for value in weights)) / max(positive_norm, 1e-300)
                    rejected = effect_ratio <= self.placebo_effect_tolerance
                else:
                    effect_ratio = None
                    rejected = status in REJECTION_STATUSES
                entry["effect_ratio"] = effect_ratio
                entry["rejected"] = rejected
                if status == "undetermined":
                    entry["undetermined"] = True
                rejection_total += 1
                if rejected:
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
                },
            },
            "cases": details,
            "provenance": {
                "scoring": "analytic truth independent of estimator",
                "missing": provenance_missing,
            },
        }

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
