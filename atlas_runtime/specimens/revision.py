"""The revision executor: carry-over made real.

`provenance.revision_path` decides whether a representation transforms with a source revision
or must refit. This module executes the carry-over: a revision-invariant representation
separates structure from values (the parametric bridge does exactly this — weights are
parameters, not baked constants), so a source revision is exact parameter substitution,
not refitting. Refit-required representations are refused explicitly — the executor never
silently approximates a refit.
"""

from __future__ import annotations

from fractions import Fraction

from .provenance import revision_path, validate


def execute_revision(declaration, new_revision, new_parameter_values):
    """Transform a revision-invariant specimen to a new source revision.

    new_parameter_values maps parameter names to exact values (rationals or rational strings)
    of the revised source. The transformation substitutes values only — the structure
    (terms, outputs, inputs) is untouched, which is exactly what revision-invariance means:
    the symbolic form is exact for all weight values, so revising weights cannot invalidate it."""
    validate(declaration)
    path = revision_path(declaration, new_revision)
    if path["action"] != "carry-over":
        return {"status": "refused", "reason": "refit-required",
                "semantics": path["semantics"],
                "semantics_note": "the executor never silently approximates a refit — refit explicitly or use a revision-invariant representation"}
    parameters = declaration.get("parameters")
    if not isinstance(parameters, list) or not parameters:
        raise ValueError("revision-invariant carry-over requires a parametric declaration")
    missing = [name for name in parameters if name not in new_parameter_values]
    if missing:
        raise ValueError(f"revised source did not supply all parameters — missing: {missing}; "
                         f"partial substitution would silently mix revisions")
    values = {name: Fraction(str(new_parameter_values[name])) for name in parameters}
    out = dict(declaration)
    prov = dict(out["provenance"])
    prov["source_revision"] = str(new_revision)
    prov["carried_from"] = str(declaration["provenance"]["source_revision"])
    out["provenance"] = prov
    return {
        "status": "carried-over",
        "declaration": out,
        "parameter_values": {name: str(v) for name, v in values.items()},
        "semantics": "exact substitution into a revision-invariant structure — "
                     "no fitting, no approximation, no forward passes",
    }
