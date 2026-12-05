"""The machine-readable registry of Atlas fictional-model objects.

Why this module exists
----------------------
Until now the only self-description of the fictional-model system was a prose paragraph in
specimens/__init__.py that enumerated roughly twenty groups of module names. Prose cannot
answer "which objects exist, what role each plays, what evidence it may support, what it must
never be used for", and it rots silently the moment a module is added. This module plus its
data table (atlas_runtime/data/fictional_models.json) is the authoritative answer.

Contract (docs/FICTIONAL_MODEL_STRATA.md)
-----------------------------------------
* role is F1 (equivalent representative), F2 (transparent specimen) or F3 (calibration
  standard). An F3 object MUST declare truth_source: how its truth was locked at construction
  and how it travels with the specimen.
* precision is the strongest precision level the object can produce as a certificate. Lower
  outputs of the same object are proposals only (see evidence_levels).
* dummy_strata names the virtual-variable layers the object covers: V1 (structural absence),
  V2 (weight-level zero), V3 (resolution-bounded, NOT a virtual variable).
* placebo_axes declares the concrete axes. A V1/V2 axis must not declare a tolerance; a V3
  axis must declare kind=resolution_bounded with a finite positive tolerance. This is the
  same vocabulary atlas check enforces in rsi.placebo_axis_consistent, so the two
  enforcement points cannot drift apart.

Completeness is mechanical: every implementation module under atlas_runtime/specimens must be
claimed by exactly one registry entry. A module that exists but is not registered is an
orphan and fails self_check. The registry cannot rot silently.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from ..contract.generated import schema_id

SCHEMA = schema_id("fictional_model_registry")
CHECK_SCHEMA = schema_id("fictional_model_registry_check")
CATALOGUE_SCHEMA = schema_id("fictional_model_catalogue")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "fictional_models.json"
PACKAGE_ROOT = Path(__file__).resolve().parent

ROLES = ("F1", "F2", "F3")
PRECISIONS = ("P0", "P1", "P2", "P3", "P4")
DUMMY_STRATA = ("V1", "V2", "V3")
PLACEBO_KINDS = ("structural_zero", "weight_zero", "resolution_bounded")

#: The stratum a placebo kind belongs to. V3 is resolution-bounded approximation, not a
#: virtual variable, and may never be counted as an exact placebo zero.
KIND_STRATUM = {
    "structural_zero": "V1",
    "weight_zero": "V2",
    "resolution_bounded": "V3",
}

_CACHE = {}


# --- loading -----------------------------------------------------------------------

def load(path=None):
    """Load the registry data table. Cached per path; use reload() to re-read."""
    target = Path(path) if path is not None else DATA_PATH
    key = str(target)
    if key not in _CACHE:
        with target.open("r", encoding="utf-8") as handle:
            _CACHE[key] = json.load(handle)
    return _CACHE[key]


def reload(path=None):
    """Drop the cache and re-read the data table from disk."""
    target = Path(path) if path is not None else DATA_PATH
    _CACHE.pop(str(target), None)
    return load(target)


def entries():
    """Every registered fictional-model object, in declaration order."""
    return list(load()["entries"])


def entry(entry_id):
    """One registered object by id, or None."""
    for row in entries():
        if row["id"] == entry_id:
            return row
    return None


# --- the single entry point ---------------------------------------------------------

def describe(role=None, precision=None, stratum=None, module=None):
    """Structured self-description of the fictional-model system.

    This is the single entry point: the answer an agent gets when it asks "what fictional
    models exist, what can each one do, and what must it never be used for". The content is
    read from the registry data table, never from a second hand-written list.
    """
    selected = []
    for row in entries():
        if role is not None and row.get("role") != role:
            continue
        if precision is not None and row.get("precision") != precision:
            continue
        if stratum is not None and stratum not in row.get("dummy_strata", ()):
            continue
        if module is not None and module not in row.get("modules", ()):
            continue
        selected.append({
            "id": row["id"],
            "title": row.get("title", ""),
            "summary": row.get("summary", ""),
            "role": row.get("role"),
            "precision": row.get("precision"),
            "dummy_strata": list(row.get("dummy_strata", ())),
            "placebo_axes": [dict(axis) for axis in row.get("placebo_axes", ())],
            "truth_source": row.get("truth_source"),
            "admissible_evidence": list(row.get("admissible_evidence", ())),
            "forbidden_uses": list(row.get("forbidden_uses", ())),
            "entry": dict(row.get("entry", {})),
            "self_check": dict(row.get("self_check", {})),
            "modules": list(row.get("modules", ())),
        })
    return {
        "schema": CATALOGUE_SCHEMA,
        "contract": load().get("contract"),
        "count": len(selected),
        "filters": {"role": role, "precision": precision, "stratum": stratum, "module": module},
        "entries": selected,
    }


def as_payload():
    """The whole registry plus a coverage census. One object, one truth."""
    doc = load()
    claimed = set()
    for row in doc["entries"]:
        claimed.update(row.get("modules", ()))
    implemented = implementation_modules()
    return {
        "schema": SCHEMA,
        "version": doc.get("version"),
        "contract": doc.get("contract"),
        "roles": doc.get("roles", {}),
        "precisions": doc.get("precisions", {}),
        "dummy_strata": doc.get("dummy_strata", {}),
        "coverage_rule": doc.get("coverage_rule", ""),
        "counts": {
            "entries": len(doc["entries"]),
            "implementation_modules": len(implemented),
            "claimed_modules": len(claimed),
            "orphan_modules": len(implemented - claimed),
            "unknown_claimed_modules": len(claimed - implemented),
        },
        "entries": doc["entries"],
    }


# --- coverage census ----------------------------------------------------------------

def implementation_modules():
    """Every implementation module of the fictional-model package.

    Package markers (init) and test modules are not fictional-model objects; they are
    listed as declared exclusions in the data table instead of being silently skipped.
    """
    found = set()
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        relative = path.relative_to(PACKAGE_ROOT)
        if relative.name == "__init__.py":
            continue
        if "tests" in relative.parts:
            continue
        found.add("atlas_runtime.specimens." + ".".join(relative.with_suffix("").parts))
    return found


def excluded_modules():
    """Modules deliberately outside the registry, with the reason each one is excluded."""
    return dict(load().get("excluded_modules", {}))


# --- the mechanized self-check ------------------------------------------------------

def _rational(text):
    from fractions import Fraction

    return Fraction(str(text))


def _is_finite_positive(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return False
    return value == value and value not in (float("inf"), float("-inf")) and value > 0.0


def _module_file(module_name):
    """Where a dotted module name lives, relative to the repository root."""
    return PACKAGE_ROOT.parent.parent.joinpath(*module_name.split(".")).with_suffix(".py")


def _entry_symbol_exists(module_name, symbol):
    """Static check: does the module define this symbol at module level?

    The check is static on purpose. Importing every registered module would pull
    optional dependencies (torch, onnx, scipy) into the check and turn a missing
    optional package into a registry defect. What the registry claims is a definition in
    the source, so that is what is checked.
    """
    path = _module_file(module_name)
    if not path.is_file():
        return False, "module file %s does not exist" % path
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError) as error:
        return False, "module source is unreadable: %s" % error
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == symbol:
                return True, ""
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == symbol:
                    return True, ""
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == symbol:
                return True, ""
    return False, "module defines no module-level symbol %r" % symbol


def violations():
    """Every way the registry can be wrong, as explicit strings. Empty means consistent."""
    out = []
    doc = load()
    if doc.get("schema") != SCHEMA:
        out.append("registry schema must be %r, got %r" % (SCHEMA, doc.get("schema")))
    rows = doc.get("entries")
    if not isinstance(rows, list) or not rows:
        return out + ["registry has no entries"]

    seen_ids = set()
    claimed = {}
    for row in rows:
        ident = row.get("id")
        if not ident:
            out.append("entry without an id")
            continue
        if ident in seen_ids:
            out.append("duplicate entry id %r" % ident)
        seen_ids.add(ident)

        role = row.get("role")
        if role not in ROLES:
            out.append("%s: role must be one of %s, got %r" % (ident, list(ROLES), role))
        precision = row.get("precision")
        if precision not in PRECISIONS:
            out.append("%s: precision must be one of %s, got %r" % (ident, list(PRECISIONS), precision))

        truth = row.get("truth_source")
        if role == "F3" and not truth:
            out.append("%s: an F3 calibration standard must declare truth_source" % ident)
        if truth:
            for field in ("locked_at", "distribution"):
                if not truth.get(field):
                    out.append("%s: truth_source must declare %r" % (ident, field))

        strata = row.get("dummy_strata")
        if not isinstance(strata, list) or any(item not in DUMMY_STRATA for item in strata):
            out.append("%s: dummy_strata must be a subset of %s" % (ident, list(DUMMY_STRATA)))
            strata = []

        axes = row.get("placebo_axes")
        if not isinstance(axes, list):
            out.append("%s: placebo_axes must be a list" % ident)
            axes = []
        kinds_seen = set()
        for axis in axes:
            name = axis.get("name")
            kind = axis.get("kind")
            if kind not in PLACEBO_KINDS:
                out.append("%s: placebo axis %r has unknown kind %r" % (ident, name, kind))
                continue
            kinds_seen.add(kind)
            tolerance = axis.get("tolerance")
            if kind in ("structural_zero", "weight_zero"):
                if tolerance is not None:
                    out.append("%s: placebo axis %r is %s and must not declare a tolerance"
                               % (ident, name, kind))
            else:
                if tolerance is None or not _is_finite_positive(tolerance):
                    out.append("%s: placebo axis %r is resolution_bounded and must declare a "
                               "finite positive tolerance" % (ident, name))
            if KIND_STRATUM[kind] not in strata:
                out.append("%s: placebo axis %r is %s but dummy_strata does not cover %s"
                           % (ident, name, kind, KIND_STRATUM[kind]))
        for stratum in strata:
            wanted = [kind for kind, owner in KIND_STRATUM.items() if owner == stratum]
            if not any(kind in kinds_seen for kind in wanted):
                out.append("%s: dummy_strata covers %s but no placebo axis of that kind is declared"
                           % (ident, stratum))

        admissible = row.get("admissible_evidence")
        if not isinstance(admissible, list) or not admissible:
            out.append("%s: admissible_evidence must be a nonempty list" % ident)
        forbidden = row.get("forbidden_uses")
        if not isinstance(forbidden, list) or not forbidden:
            out.append("%s: forbidden_uses must be a nonempty list" % ident)

        target = row.get("entry")
        if not isinstance(target, dict) or not target.get("module") or not target.get("symbol"):
            out.append("%s: entry must name a module and a symbol" % ident)
        else:
            module_name = target["module"]
            if module_name not in row.get("modules", ()):
                out.append("%s: entry module %r must also be claimed in modules" % (ident, module_name))
            ok, reason = _entry_symbol_exists(module_name, target["symbol"])
            if not ok:
                out.append("%s: entry %s:%s is not resolvable - %s"
                           % (ident, module_name, target["symbol"], reason))

        self_check = row.get("self_check")
        if not isinstance(self_check, dict) or not self_check.get("method") or not self_check.get("test"):
            out.append("%s: self_check must declare a method and a test" % ident)

        for module_name in row.get("modules", ()):
            if module_name in claimed:
                out.append("module %r is claimed by two entries (%s and %s)"
                           % (module_name, claimed[module_name], ident))
            else:
                claimed[module_name] = ident

    implemented = implementation_modules()
    for module_name in sorted(implemented - set(claimed)):
        out.append("orphan module %r exists but is registered nowhere" % module_name)
    for module_name in sorted(set(claimed) - implemented):
        out.append("registered module %r does not exist on disk" % module_name)
    return out


def self_check():
    """The registry census: consistent or not, with the evidence for the answer."""
    problems = violations()
    doc = load()
    claimed = set()
    for row in doc.get("entries", []):
        claimed.update(row.get("modules", ()))
    implemented = implementation_modules()
    roles = {}
    precisions = {}
    for row in doc.get("entries", []):
        roles[row.get("role")] = roles.get(row.get("role"), 0) + 1
        precisions[row.get("precision")] = precisions.get(row.get("precision"), 0) + 1
    return {
        "schema": CHECK_SCHEMA,
        "status": "ok" if not problems else "failed",
        "violations": problems,
        "counts": {
            "entries": len(doc.get("entries", [])),
            "implementation_modules": len(implemented),
            "claimed_modules": len(claimed),
            "orphan_modules": len(implemented - claimed),
            "roles": roles,
            "precisions": precisions,
        },
    }


# --- command line -------------------------------------------------------------------

def _print_catalogue(payload):
    for row in payload["entries"]:
        print("%-46s %-3s %-3s %-8s %s"
              % (row["id"], row["role"], row["precision"],
                 ",".join(row["dummy_strata"]) or "-", row["title"]))
        for item in row["admissible_evidence"]:
            print("    may  : %s" % item)
        for item in row["forbidden_uses"]:
            print("    must not: %s" % item)
        print("    entry : %s:%s" % (row["entry"]["module"], row["entry"]["symbol"]))
    print("total: %d" % payload["count"])
