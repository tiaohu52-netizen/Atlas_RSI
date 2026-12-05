"""Machine obligations for specimen-side scientific claims.

An obligation drives a shipped code path, reads the machine-readable fields that path
emits, and compares them with an expectation derived from the experiment declaration or
with an independently computed reference.  The ledger is emitted in the vocabulary the
repository already uses for explanation obligations, so a claim cannot be closed while
its evidence is unbound, and a reading that cannot be taken stays a named state instead
of becoming a pass.
"""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction

from ..py_discipline import tool_schema_id

SCHEMA_LEDGER = tool_schema_id("obligation_ledger")
SCHEMA_OBLIGATION = tool_schema_id("explanation_obligation")

MET = "met"
VIOLATED = "violated"
UNMEASURABLE = "unmeasurable"

STATUS_FOR = {MET: "locally_closed", VIOLATED: "contradicted", UNMEASURABLE: "open"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      default=str)


def content_digest(value):
    return "sha256:" + hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def exact(value):
    """Reduce a reading to an exact rational, or None when it is not one."""
    if isinstance(value, bool) or isinstance(value, float):
        return None
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            return None
    return None


def divide_by(value, count):
    """One float per count, evaluated as a tensor quotient so it stays a reading."""
    import torch

    return float((torch.tensor([float(value)], dtype=torch.float64) / float(count))[0])


def reading(quantity, kind, comparison, observed, expected, rule, judgment,
            tolerance=None, tolerance_source=None, reason=""):
    """One measured quantity, the expectation it is judged against, and the outcome."""
    return {
        "quantity": quantity,
        "kind": kind,
        "comparison": comparison,
        "observed": observed,
        "expected": expected,
        "tolerance": tolerance,
        "tolerance_source": tolerance_source,
        "rule": rule,
        "judgment": judgment,
        "reason": reason,
    }


def decide(readings):
    """A violation outranks an unmeasured reading; silence never outranks either."""
    for row in readings:
        if row["judgment"] == VIOLATED:
            return VIOLATED
    for row in readings:
        if row["judgment"] == UNMEASURABLE:
            return UNMEASURABLE
    return MET


def obligation(claim_id, subject_id, proposition_kind, readings, command, extra=None):
    """Assemble one explanation obligation around its readings."""
    judgment = decide(readings)
    kinds = sorted({row["kind"] for row in readings})
    relations = sorted({row["comparison"] for row in readings})
    bindings = {}
    for kind in kinds:
        bindings[kind] = [row["quantity"] for row in readings if row["kind"] == kind]
    for relation in relations:
        bindings[relation] = [row["quantity"] for row in readings
                              if row["comparison"] == relation]
    counterexamples = [row["quantity"] for row in readings if row["judgment"] == VIOLATED]
    unresolved = [row["reason"] or row["quantity"] for row in readings
                  if row["judgment"] == UNMEASURABLE]
    provenance = {"claim_id": claim_id, "command": command, "readings": readings}
    if extra:
        provenance.update(extra)
    return {
        "schema": SCHEMA_OBLIGATION,
        "id": claim_id,
        "subject_id": subject_id,
        "proposition_kind": proposition_kind,
        "owner": "atlas_runtime.specimen_obligations",
        "candidate_digest": content_digest(readings),
        "required_evidence": {
            "observation_kinds": kinds,
            "comparison_relations": relations,
            "counterfactual_required": False,
            "negative_cases_required": False,
            "independent_verifier_required": True,
        },
        "evidence_bindings": bindings,
        "verifier_refs": [row["quantity"] for row in readings
                          if row["kind"] == "independent_reference"],
        "dependency_obligation_refs": [],
        "counterexample_refs": counterexamples,
        "unavailable_authority": [],
        "unresolved": unresolved,
        "status": STATUS_FOR[judgment],
        "provenance": provenance,
    }


def decide_from_obligations(obligations):
    statuses = {row["status"] for row in obligations}
    if "contradicted" in statuses:
        return VIOLATED
    if "open" in statuses:
        return UNMEASURABLE
    return MET


def ledger(obligations, command):
    """The ledger of obligations plus the aggregate judgment over them."""
    rows = list(obligations)
    return {
        "schema": SCHEMA_LEDGER,
        "claim_set": "specimen.scientific_claims.v1",
        "judgment": decide_from_obligations(rows),
        "command": command,
        "obligations": rows,
    }
