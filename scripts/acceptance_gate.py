#!/usr/bin/env python3
"""Atlas project acceptance gate bound to the repository's canonical baseline."""
from __future__ import annotations
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atlas_runtime.py_discipline import declared, tool_schema_id
from atlas_runtime.tool_args import parse
BASELINE = ROOT / "acceptance_debt_baseline.json"
UNRESOLVED = set(declared('acceptance_gate.UNRESOLVED'))
GATES = set(declared('acceptance_gate.GATES'))
# Generic ledger metadata is not evidence of a claim.  Keep a small set of
# connective words out of the binding check, while requiring at least one
# claim-specific term to occur in the cited evidence or resolver source.
CLAIM_STOPWORDS = set(declared('acceptance_gate.CLAIM_STOPWORDS'))
INACTIVE_LIFECYCLES = set(declared('acceptance_gate.INACTIVE_LIFECYCLES'))
INACTIVE_PATH_MARKERS = set(declared('acceptance_gate.INACTIVE_PATH_MARKERS'))


def read(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def digest(value: object) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(data).hexdigest()


def entry_map(ledger: dict) -> dict[str, dict]:
    entries = ledger.get("entries", [])
    return {e["debt_id"]: e for e in entries if isinstance(e, dict) and isinstance(e.get("debt_id"), str)}


def validate(ledger: dict, label: str) -> list[str]:
    errors: list[str] = []
    if ledger.get("schema") != tool_schema_id("acceptance_debt"):
        errors.append(f"{label}: schema must be atlas.acceptance_debt/1")
    entries = ledger.get("entries")
    if not isinstance(entries, list) or not entries:
        return errors + [f"{label}: entries must be a non-empty array"]
    seen: set[str] = set()
    for i, e in enumerate(entries):
        at = f"{label}.entries[{i}]"
        if not isinstance(e, dict):
            errors.append(f"{at}: entry must be an object")
            continue
        debt_id = e.get("debt_id")
        if not isinstance(debt_id, str) or not debt_id.strip():
            errors.append(f"{at}: debt_id must be non-empty")
        elif debt_id in seen:
            errors.append(f"{at}: duplicate debt_id {debt_id}")
        else:
            seen.add(debt_id)
        if e.get("gate") not in GATES:
            errors.append(f"{at}: invalid gate")
        if e.get("status") not in UNRESOLVED | {"resolved"}:
            errors.append(f"{at}: invalid status {e.get('status')!r}")
        for field in ("claim", "evidence", "resolution", "owner"):
            if not isinstance(e.get(field), str) or not e[field].strip():
                errors.append(f"{at}: {field} must be non-empty")
    return errors


def evidence_files(reference: str, label: str, errors: list[str]) -> list[Path]:
    """Resolve semicolon-separated repo paths with optional :line or ::symbol suffix."""
    result: list[Path] = []
    for raw in (p.strip() for p in reference.split(";")):
        if not raw:
            errors.append(f"{label}: empty evidence reference")
            continue
        candidate = raw.split("::", 1)[0]
        candidate = re.sub(r":\d+(?:-\d+)?$", "", candidate)
        path = (ROOT / candidate).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            errors.append(f"{label}: evidence file does not exist in repository: {raw}")
            continue
        result.append(path)
    return result


def _claim_terms(claim: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", claim.lower())
    return {word for word in words if len(word) >= 4 and word not in CLAIM_STOPWORDS}


def _matches(document, expected):
    """Match a claim's declared JSON Pointers in the same measurement record."""
    for pointer, value in expected.items():
        item = document
        try:
            for key in pointer[1:].split("/"):
                key = key.replace("~1", "/").replace("~0", "~")
                if isinstance(item, list):
                    if re.fullmatch(r"0|[1-9][0-9]*", key) is None:
                        return False
                    item = item[int(key)]
                else:
                    item = item[key]
        except (KeyError, IndexError, TypeError):
            return False
        if type(item) is not type(value) or item != value:
            return False
    return True


def verify_references(entry: dict, label: str, errors: list[str], *, retain_legacy_binding=False) -> None:
    evidence = evidence_files(entry.get("evidence", ""), f"{label}.evidence", errors)
    resolved = evidence_files(entry.get("resolved_by", ""), f"{label}.resolved_by", errors)
    if entry.get("status") != "resolved":
        return
    if not resolved:
        errors.append(f"{label}: resolved entry must retain file-backed resolved_by")
    # resolved_by must cite the evidence itself, not merely an unrelated existing path.
    if evidence and resolved and not set(evidence).intersection(resolved):
        errors.append(f"{label}: resolved_by must cite at least one evidence file")
    texts: list[str] = []
    records = []
    for path in set(evidence + resolved):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            texts.append(text)
        except OSError as exc:
            errors.append(f"{label}: cannot read evidence {path.relative_to(ROOT)}: {exc}")
            continue
        if path in evidence:
            try:
                records.append(json.loads(text))
            except ValueError:
                pass
    if "evidence_match" in entry:
        expected = entry["evidence_match"]
        if (not isinstance(expected, dict) or not expected or
                any(not isinstance(k, str) or not k.startswith("/") or re.search(r"~(?![01])",k) for k in expected)):
            errors.append(f"{label}: evidence_match requires JSON Pointers and their expected values")
        elif not any(_matches(record, expected) for record in records):
            errors.append(f"{label}: resolved evidence is not bound to the declared observations {expected}")
        if not retain_legacy_binding:
            return
    # A resolved ledger row must be bound to claim-specific source content.  A
    # path that merely exists (even if it is a real test) cannot establish an
    # unrelated claim.  Requiring two substantive claim terms avoids treating
    # generic words such as "execution" as proof of arbitrary obligations.
    terms = _claim_terms(entry.get("claim", ""))
    cited_terms = set(re.findall(r"[a-z0-9]+", "\n".join(texts).lower()))
    overlap = terms & cited_terms
    if len(overlap) < 2:
        errors.append(
            f"{label}: resolved evidence is not bound to claim/code or real test evidence "
            f"(claim terms matched: {', '.join(sorted(overlap)) or 'none'})"
        )


def _record_is_active(data: dict, path: Path, root: Path) -> bool:
    """Return whether a ledger is a current workspace input.

    Canonical baseline is consumed separately by ``main`` for before comparison.
    Historical/superseded snapshots must remain available for provenance, but do
    not contribute current unresolved workspace debt.
    """
    try:
        if path.resolve() == BASELINE.resolve():
            return False
    except OSError:
        pass
    rel_parts = {part.lower() for part in path.relative_to(root).parts}
    if rel_parts & INACTIVE_PATH_MARKERS:
        return False
    lifecycle = data.get("lifecycle", data.get("ledger_status", data.get("record_status")))
    if isinstance(lifecycle, str) and lifecycle.lower() in INACTIVE_LIFECYCLES:
        return False
    if data.get("superseded") is True or data.get("active") is False:
        return False
    return True


def _ledger_files(root):
    excluded = {".git", ".venv", "node_modules", "target", "__pycache__", ".pytest_cache", ".ruff_cache"}
    scratch = {root/"work"/"tmp"}
    if os.environ.get("ATLAS_TMPDIR"):
        scratch.add(Path(os.environ["ATLAS_TMPDIR"]).resolve())
    for directory, folders, files in os.walk(root):
        parent = Path(directory)
        if (parent.parent == root/"work"/"releases" and "package.json" in files and
                (parent/"runtime/atlas_runtime/__init__.py").is_file()):
            folders.clear()
            continue
        folders[:] = [name for name in folders if name not in excluded and name.lower() not in INACTIVE_PATH_MARKERS
                      and parent/name not in scratch]
        yield from (parent/name for name in files if name.endswith(".json"))


def unresolved_workspace(root: Path = ROOT) -> dict:
    debts: list[dict] = []
    obligations: list[dict] = []
    debt_kind, ledger_kind, report_kind = (tool_schema_id(k) for k in ("acceptance_debt", "obligation_ledger", "obligation_report"))
    for path in _ledger_files(root):
        rel = str(path.relative_to(root))
        try:
            data = read(path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            # 读不出来 ≠ 没有债务：截断或写坏的账本必须记成未解决记录，
            # 否则门禁会把「看不见的债务」当成「没有债务」。
            obligations.append({"source": rel, "id": None, "status": "unreadable",
                                "unresolved": ["ledger-unreadable: %s" % exc]})
            continue
        except ValueError:
            # 合法 JSON 但不是对象：账本必须是带 schema 的对象，这是正面判定而非读取失败。
            continue
        schema = data.get("schema")
        if schema not in (debt_kind, ledger_kind, report_kind) or not _record_is_active(data, path, root):
            continue
        if schema == debt_kind:
            for e in data.get("entries", []):
                if isinstance(e, dict) and e.get("status") in UNRESOLVED:
                    debts.append({"source": rel, "id": e.get("debt_id"), "status": e.get("status")})
        if schema == ledger_kind:
            for e in data.get("obligations", []):
                if isinstance(e, dict) and (e.get("status") not in {"resolved", "locally_closed", "closed"} or e.get("unresolved")):
                    obligations.append({"source": rel, "id": e.get("id"), "status": e.get("status"), "unresolved": e.get("unresolved", [])})
        elif schema == report_kind:
            for e in data.get("obligations", []):
                if isinstance(e, dict) and (e.get("effective_status") not in {"resolved", "locally_closed", "closed"} or e.get("unresolved")):
                    obligations.append({"source": rel, "id": e.get("id"), "status": e.get("effective_status"), "unresolved": e.get("unresolved", [])})
    return {"acceptance_debt": debts, "obligations": obligations}


def main(argv=None) -> int:
    args = parse("acceptance_gate", argv)
    errors: list[str] = []
    try:
        before = read(BASELINE)
        if args.before and read(args.before) != before:
            errors.append("before: caller-supplied baseline differs from canonical acceptance_debt_baseline.json")
        after = read(args.after)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"ok": False, "project_status": "not_established", "errors": [str(exc)]}, indent=2))
        return 1

    errors += validate(before, "canonical baseline") + validate(after, "after")
    old, new = entry_map(before), entry_map(after)
    introduced = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    if removed:
        errors.append("debt ids cannot disappear; retain lineage and mark resolved: " + ", ".join(removed))
    # A newly discovered gap may only enter the ledger already closed. Recording
    # open debt would dilute the ratchet; a found-and-fixed gap keeps its lineage
    # and still has to pass the same evidence binding as a baseline row.
    introduced_open = [debt_id for debt_id in introduced if new[debt_id].get("status") in UNRESOLVED]
    if introduced_open:
        errors.append("new unresolved debt ids are forbidden: " + ", ".join(introduced_open))
    for debt_id in introduced:
        if not str(new[debt_id].get("introduced_by") or "").strip():
            errors.append(f"{debt_id}: a newly introduced debt id must declare introduced_by")
        if new[debt_id].get("status") == "resolved":
            verify_references(new[debt_id], debt_id, errors)
    for debt_id in sorted(set(old) & set(new)):
        a, b = old[debt_id], new[debt_id]
        label = f"{debt_id}"
        if a.get("claim") != b.get("claim"):
            errors.append(f"{label}: claim changed")
        if "evidence_match" in a and a["evidence_match"] != b.get("evidence_match"):
            errors.append(f"{label}: declared observations changed")
        if a.get("status") == "resolved" and b.get("status") != "resolved":
            errors.append(f"{label}: resolved debt was reopened")
        if b.get("status") == "resolved":
            verify_references(b, label, errors, retain_legacy_binding="evidence_match" not in a)

    unresolved = unresolved_workspace()
    # A ledger-only resolution is itself current repository debt: report the
    # failed evidence binding as an obligation so project status cannot be
    # established merely because no separate obligation ledger was edited.
    binding_errors = [error for error in errors if "resolved evidence is not bound" in error]
    unresolved["obligations"].extend(
        {"source": "acceptance_debt_baseline.json", "id": error.split(":", 1)[0],
         "status": "unresolved", "unresolved": ["claim-evidence-binding"]}
        for error in binding_errors
    )
    before_count = sum(e.get("status") in UNRESOLVED for e in old.values())
    after_count = sum(e.get("status") in UNRESOLVED for e in new.values())
    resolved = sorted(i for i in set(old) & set(new) if old[i].get("status") in UNRESOLVED and new[i].get("status") == "resolved")
    if after_count >= before_count:
        errors.append(f"unresolved debt did not decrease: before={before_count}, after={after_count}")
    if unresolved["acceptance_debt"]:
        errors.append(f"repository contains {len(unresolved['acceptance_debt'])} unresolved acceptance debt records")
    if unresolved["obligations"]:
        errors.append(f"repository contains {len(unresolved['obligations'])} unresolved obligation records")

    ok = not errors
    report = {
        "schema": tool_schema_id("acceptance_report"),
        "baseline": str(BASELINE.relative_to(ROOT)),
        "baseline_digest": digest(before),
        "after": str(args.after),
        "before_count": before_count,
        "after_count": after_count,
        "resolved": resolved,
        "introduced": introduced,
        "removed": removed,
        "net_delta": after_count - before_count,
        "gates": {g: {"before": sum(e.get("gate") == g and e.get("status") in UNRESOLVED for e in old.values()), "after": sum(e.get("gate") == g and e.get("status") in UNRESOLVED for e in new.values())} for g in sorted(GATES)},
        "repository_unresolved": unresolved,
        "project_status": "established" if ok else "not_established",
        "ok": ok,
        "errors": errors,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if ok else 1
