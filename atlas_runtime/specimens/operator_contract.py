"""Unified operator contract across finite multilinear surfaces and parametric polynomials.

Both engines already share one call shape — study(source, surrogate, domain, operators, steps) —
and both are exact (P0 evidence grade). What was missing: one certificate envelope, one
dispatcher, and fail-closed routing. This module is that contract:

  * route(source_format) picks the engine — unknown formats are refused, never guessed;
  * wrap(engine, report) normalizes any engine report into the unified certificate envelope,
    tagging evidence level P0 (both engines compute exact rational/symbolic results) with
    mandatory provenance — downstream consumers read one format, not two;
  * the envelope preserves the engine-native report verbatim under "engine_report" — the
    contract normalizes presentation, never rewrites evidence.
"""

from __future__ import annotations

UNIFIED_FORMAT = "atlas-operator-certificate-v1"

_ENGINES = {
    "atlas-multilinear-specimen-v1": "multilinear",
    "atlas-parametric-polynomial-specimen-v1": "parametric-polynomial",
}


def route(source_format):
    """Fail-closed engine routing: unknown specimen formats are refused, never guessed."""
    if source_format not in _ENGINES:
        raise ValueError(f"no engine registered for format {source_format!r} — "
                         f"registered: {sorted(_ENGINES)}")
    return _ENGINES[source_format]


def study_unified(source, surrogate, domain, operators, steps, **overrides):
    """Dispatch to the correct engine by source format and wrap the verdict in the unified
    certificate envelope."""
    fmt = source.get("format") if isinstance(source, dict) else None
    engine = route(fmt)
    if engine == "multilinear":
        from .operators import study
        report = study(source, surrogate, domain, operators, steps, **overrides)
    else:
        from .polynomial_operators import study_polynomial
        report = study_polynomial(source, surrogate, domain, operators, steps, **overrides)
    return wrap(engine, report, source, surrogate)


def wrap(engine, report, source=None, surrogate=None):
    """Normalize an engine-native report into the unified certificate envelope."""
    if not isinstance(report, dict) or "status" not in report:
        raise ValueError("engine report must be a dict bearing a status — refusing to wrap anything else")
    return {
        "format": UNIFIED_FORMAT,
        "engine": engine,
        "status": report["status"],
        "evidence": {
            "level": "P0",
            "basis": "exact rational/symbolic computation — both engines are theorem-grade",
            "provenance": {"engine": engine,
                           "source_format": (source or {}).get("format"),
                           "surrogate_format": (surrogate or {}).get("format") if isinstance(surrogate, dict) else None},
        },
        "semantics": report.get("semantics", ""),
        "engine_report": report,
    }


# --- forward-only specimens: capability honesty (2026-11-25) ---------------------
#
# A forward-only specimen exposes nothing but input->output evaluation. The exact oracle's
# minimality theorem is algebraic (corner independence of multilinear surfaces); symbolic
# training requires parameterized structure. Neither is definable on an opaque forward —
# the honest contract is a capability matrix with fail-closed routing, not emulation.

FORWARD_ONLY_FORMAT = "atlas-forward-only-specimen-v1"

#: operators classified by the structure they require. Evaluation-composed operators act on
#: forward outputs only; structural operators require algebraic access the specimen lacks.
CAPABILITIES = {
    "multilinear": {"oracle_minimal_language", "symbolic_training", "operator_transport", "evaluation"},
    "parametric-polynomial": {"operator_transport", "evaluation", "ideal_membership"},
    "forward-only": {"evaluation"},
}

STRUCTURAL_OPERATORS = {"oracle_minimal_language", "symbolic_training", "ideal_membership"}


def capability_matrix(source_format):
    """The honest capability surface of a specimen format. Unknown formats: empty, and routing
    will refuse them anyway — never guessed."""
    if source_format == FORWARD_ONLY_FORMAT:
        return sorted(CAPABILITIES["forward-only"])
    try:
        engine = route(source_format)
    except ValueError:
        return []
    return sorted(CAPABILITIES.get(engine, ()))


def check_operation(source_format, operation):
    """Fail-closed operation check: returns None if allowed, else the explicit refusal reason.
    The reason names the missing structure — 'cannot' must always say why."""
    fmt = source_format
    if fmt == FORWARD_ONLY_FORMAT:
        caps = CAPABILITIES["forward-only"]
    else:
        try:
            engine = route(fmt)
        except ValueError:
            return f"unknown format {fmt!r} — no capabilities, no routing"
        caps = CAPABILITIES.get(engine, set())
    if operation in caps:
        return None
    missing = "algebraic structure (multilinear/polynomial representation)" if operation in STRUCTURAL_OPERATORS else "the required specimen structure"
    return (f"operation {operation!r} is not definable on format {fmt!r}: it requires {missing}. "
            f"Available on this format: {sorted(caps)}")
