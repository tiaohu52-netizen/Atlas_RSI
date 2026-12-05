"""Source-model identity for specimen declarations.

A fictional model claiming equivalence to a source model must carry that identity in its
declaration — otherwise the equivalence claim has no referent and is meaningless. Contract:
  * provenance is optional for pure specimens (F2 transparent objects owe no source);
  * any declaration asserting equivalence MUST carry complete provenance — fail-closed;
  * provenance records the chain: which source, which revision, what transformation produced
    this representation — so a source revision can transform rather than silently refit.
"""

from __future__ import annotations

FORMAT = "atlas-specimen-provenance-v1"
REQUIRED = ("source_id", "source_revision", "transformation")


def attach(declaration, source_id, source_revision, transformation, equivalence_language=None):
    """Stamp provenance onto a specimen declaration. transformation is the exact operation
    chain deriving this representation from the source (e.g. 'corner-enumeration@width-1',
    'revision-transform:fit->refit-free'). equivalence_language names the measurement language
    over which equivalence is claimed — absence means no equivalence is asserted."""
    if not source_id or not source_revision or not transformation:
        raise ValueError("provenance requires source identity, revision and transformation — partial provenance is worse than none")
    provenance = {
        "format": FORMAT,
        "source_id": str(source_id),
        "source_revision": str(source_revision),
        "transformation": str(transformation),
    }
    if equivalence_language is not None:
        provenance["equivalence_language"] = list(equivalence_language)
    out = dict(declaration)
    out["provenance"] = provenance
    return out


def validate(declaration):
    """Fail-closed validation. Rules: provenance if present must be complete and correctly
    formatted; a declaration asserting equivalence (equivalence_language or an 'equivalent_to'
    field anywhere) without provenance is rejected — the claim has no referent."""
    prov = declaration.get("provenance")
    claims_equivalence = "equivalent_to" in declaration or (
        isinstance(prov, dict) and "equivalence_language" in prov)
    if prov is None:
        if claims_equivalence:
            raise ValueError("equivalence asserted without provenance — the claim has no referent")
        return {"status": "valid", "role": "pure specimen — no source claimed"}
    if not isinstance(prov, dict) or prov.get("format") != FORMAT:
        raise ValueError(f"provenance format must be {FORMAT}")
    missing = [key for key in REQUIRED if not prov.get(key)]
    if missing:
        raise ValueError(f"incomplete provenance, missing: {missing}")
    return {"status": "valid", "source_id": prov["source_id"],
            "source_revision": prov["source_revision"],
            "equivalence_asserted": "equivalence_language" in prov}


def revision_path(declaration, new_revision):
    """What a source revision means for this representation: if the transformation is
    refit-free (revision-invariant construction), the specimen carries over; otherwise the
    honest answer is 'refit required' — never silently keep a stale representation."""
    prov = declaration.get("provenance")
    if prov is None:
        raise ValueError("no provenance — nothing to revise against")
    invariant = prov["transformation"].startswith("revision-invariant:")
    return {"source_revision": prov["source_revision"], "new_revision": str(new_revision),
            "action": "carry-over" if invariant else "refit-required",
            "semantics": "revision-invariant constructions transform with the source; "
                         "all others must refit — a stale fit is never silently kept"}
