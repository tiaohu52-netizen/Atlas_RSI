#!/usr/bin/env python3
"""Conservative Rust module audit (Python twin of integration/module-audit.cjs).

Node is not installed on every worker; this script keeps the audit runnable.
It records unresolved file modules and source files not reached from crate
roots. Inline modules and conditional compilation still need human review.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]).resolve()
CRATES = ROOT / "crates"
MOD_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z_0-9]*)\s*;")
PATH_ATTR_RE = re.compile(r"#\s*\[\s*path\s*=\s*\"([^\"]+)\"\s*\]")

visited: set[Path] = set()
errors: list[dict] = []
files: list[Path] = []


def normalize(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def list_rs(directory: Path, out: list[Path]) -> None:
    if not directory.exists():
        return
    for entry in sorted(directory.iterdir()):
        if entry.is_dir():
            list_rs(entry, out)
        elif entry.is_file() and entry.name.endswith(".rs"):
            out.append(entry)


def visit(file: Path, is_crate_root: bool = False) -> None:
    file = file.resolve()
    if file in visited:
        return
    visited.add(file)
    lines = file.read_text(encoding="utf-8").splitlines()
    name = file.stem
    module_dir = file.parent if (is_crate_root or name in ("lib", "main", "mod")) else file.parent / name
    for index, line in enumerate(lines):
        declaration = MOD_RE.match(line)
        if not declaration:
            continue
        previous = "\n".join(lines[max(0, index - 4):index])
        explicit = PATH_ATTR_RE.search(previous)
        if explicit:
            candidates = [(file.parent / explicit.group(1)).resolve()]
        else:
            candidates = [module_dir / f"{declaration.group(1)}.rs", module_dir / declaration.group(1) / "mod.rs"]
        present = [candidate for candidate in candidates if candidate.exists() and candidate.is_file()]
        if len(present) != 1:
            errors.append({
                "file": normalize(file),
                "line": index + 1,
                "module": declaration.group(1),
                "issue": "ambiguous" if present else "missing",
                "candidates": [normalize(candidate) for candidate in candidates],
            })
        else:
            visit(present[0])


for crate in sorted(CRATES.iterdir()):
    if not crate.is_dir():
        continue
    src = crate / "src"
    list_rs(src, files)
    for base in ("lib.rs", "main.rs"):
        root = src / base
        if root.exists():
            visit(root)
    for extra in (src / "bin", crate / "tests", crate / "examples"):
        if not extra.exists():
            continue
        for entry in sorted(extra.iterdir()):
            if entry.is_file() and entry.name.endswith(".rs"):
                visit(entry, True)

unreferenced = sorted(normalize(file) for file in files if file.resolve() not in visited)
result = {"visited": len(visited), "moduleErrors": errors, "unreferenced": unreferenced}
out = ROOT / "integration" / "module-audit.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"visited": len(visited), "moduleErrors": len(errors), "unreferenced": unreferenced}, ensure_ascii=False))
