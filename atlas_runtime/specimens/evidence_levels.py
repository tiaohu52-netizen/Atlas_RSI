"""Mechanized enforcement of the precision-strata contract (docs/FICTIONAL_MODEL_STRATA.md).

Every piece of evidence entering Atlas from fictional-model work carries a precision level:
  P0 exact-rational      theorem-grade, may enter the evidence chain
  P1 certified-interval  theorem-grade, width is the whole uncertainty
  P2 structural          holds over the whole weight space simultaneously
  P3 numerical-float     may propose, never convict
  P4 statistical-sample  validation only, never a certificate

Contract rules enforced here:
  1. a conclusion may only cite evidence at its own level or higher (P2/P1/P0 are
     theorem-grade for their domains; P3/P4 never support a conviction);
  2. low levels may PROPOSE (guide where to spend certification compute) — proposing
     is a distinct, legitimate role, but a proposal is not evidence;
  3. a failed certification must be restated as undecided — silently rewriting it as a
     lower-level success is level confusion and is rejected;
  4. level confusion fails closed: the consumer refuses, naming the confusion.
"""

from __future__ import annotations

LEVELS = ("P0", "P1", "P2", "P3", "P4")
THEOREM_GRADE = frozenset(("P0", "P1", "P2"))
PROPOSAL_ONLY = frozenset(("P3", "P4"))
_RANK = {level: index for index, level in enumerate(("P2", "P0", "P1", "P3", "P4"))}


class LevelConfusion(ValueError):
    """Raised when evidence is used above its precision level — the fail-closed verdict."""

    def __init__(self, evidence_level, required, context):
        self.details = {"evidence_level": evidence_level, "required": required, "context": context}
        super().__init__(
            f"level confusion: {evidence_level} evidence cannot support a {required} claim "
            f"({context}); lower strata may propose, never convict"
        )


def tag(level, payload, provenance):
    """Attach a precision level to evidence. The label is mandatory — untagged evidence
    cannot enter any consumer in this module's contract."""
    if level not in LEVELS:
        raise ValueError(f"unknown precision level: {level!r}")
    if not provenance:
        raise ValueError("evidence requires provenance — an instrument and inputs it came from")
    return {"format": "atlas-leveled-evidence-v1", "level": level,
            "payload": payload, "provenance": provenance}


def _level_of(evidence):
    if not isinstance(evidence, dict) or evidence.get("format") != "atlas-leveled-evidence-v1":
        raise ValueError("untagged evidence cannot be consumed — tag it with its precision level first")
    return evidence["level"]


def convict(evidence, claim_level, context):
    """A conviction cites evidence. Fail-closed: proposal-only strata can never convict;
    theorem-grade strata must rank at least the claim's level."""
    level = _level_of(evidence)
    if level in PROPOSAL_ONLY:
        raise LevelConfusion(level, claim_level, context)
    if claim_level in THEOREM_GRADE and _RANK[level] > _RANK[claim_level]:
        raise LevelConfusion(level, claim_level, context)
    return {"status": "admitted", "claim_level": claim_level, "evidence_level": level, "context": context}


def propose(evidence, context):
    """The legitimate low-level role: hypothesis generation, filtering, budget triage.
    Always admitted for any level — but the output is a proposal, not evidence."""
    level = _level_of(evidence)
    return {"status": "proposal", "evidence_level": level, "context": context,
            "semantics": "guides where to spend certification compute; not evidence for any claim"}


def restate_undecided(certification_report):
    """Rule 3: a failed certification is restated as undecided, never as a lower-level success.
    Admits only an explicit three-valued report; anything claiming success despite
    'certified: false' is level confusion."""
    if not isinstance(certification_report, dict) or "certified" not in certification_report:
        raise ValueError("not a three-valued certification report")
    if certification_report["certified"] is False and certification_report.get("status") == "certified":
        raise LevelConfusion("P1-failed", "P1", "certification failure rewritten as success")
    return {"status": "undecided" if not certification_report["certified"] else "certified",
            "semantics": "undecided is a legitimate third value — not success, not failure"}
