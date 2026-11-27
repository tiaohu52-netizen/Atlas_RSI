#!/usr/bin/env python3
"""Executable physical-migration gate for the Atlas workspace.

This gate checks structure and identity only. It does not edit acceptance ledgers,
regenerate snapshots, or infer semantic completion from file presence.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
#: 已退役的旧路径 ⇒ 真身模块（facade 消亡记录：bcb03af，2026-11-02，W1 结构波）。
#: 语义是**预期失败 + 真身在位**：import 旧路径必须 ModuleNotFoundError（不得复活），
#: 真身必须可导入且符号在场。这不是把检查放水——旧路径的「退役」本身成为可执行断言。
PYTHON_RETIRED_PAIRS = (
    ("atlas_runtime.component_protocol", "atlas_runtime.channels.protocol", ("ChannelMessage", "EvidenceReceipt")),
    ("atlas_runtime.component_index", "atlas_runtime.index.component_index", ("validate_index", "SCHEMA")),
)
#: 仍然合法的旧路径 ⇒ 新路径 identity（包形态的合法旧面容，非转发退役件）。
PYTHON_IDENTITY_PAIRS = (
    ("atlas_runtime.contract", "atlas_runtime.contract.core", ("Bundle", "Snapshot")),
)
EXPECTED_NEW_DIRS = ("channels", "contract", "evidence", "index", "nodes", "probes", "schema")
#: 真身模块（退役 facade 的继承者）：必须存在且带 __init__.py。
EXPECTED_CANONICAL_MODULES = ("channels/protocol.py", "index/component_index.py")
#: 已退役文件：必须**不存在**（复活守卫；同 test_cli_entry_stdlib / test_split_imports 纪律）。
RETIRED_FACADES = ("component_protocol.py", "component_index.py")


def result(name: str) -> dict[str, Any]:
    return {"name": name, "ok": True, "errors": [], "details": {}}


def check_python_structure() -> dict[str, Any]:
    out = result("python_responsibility_dirs_and_retired_facades")
    runtime = ROOT / "atlas_runtime"
    for directory in EXPECTED_NEW_DIRS:
        path = runtime / directory
        if not path.is_dir() or not (path / "__init__.py").is_file():
            out["errors"].append(f"missing responsibility package: atlas_runtime/{directory}")
    for module in EXPECTED_CANONICAL_MODULES:
        if not (runtime / module).is_file():
            out["errors"].append(f"missing canonical module: atlas_runtime/{module}")
    for facade in RETIRED_FACADES:
        path = runtime / facade
        if path.is_file():
            out["errors"].append(
                f"retired facade resurrected: atlas_runtime/{facade}（bcb03af 已退役；"
                "旧路径必须保持不存在，真身在 channels/ 与 index/）")
    out["details"]["responsibility_dirs"] = list(EXPECTED_NEW_DIRS)
    out["details"]["canonical_modules"] = list(EXPECTED_CANONICAL_MODULES)
    out["details"]["retired_facades_expected_absent"] = [f"atlas_runtime/{x}" for x in RETIRED_FACADES]
    out["ok"] = not out["errors"]
    return out


def check_python_identity() -> dict[str, Any]:
    out = result("python_import_identity")
    code = """import importlib, json
retired = json.loads(__import__('os').environ['ATLAS_RETIRED_PAIRS'])
live = json.loads(__import__('os').environ['ATLAS_IDENTITY_PAIRS'])
checks = []
for legacy_name, new_name, names in retired:
    entry = {'legacy': legacy_name, 'new': new_name, 'retired': True,
             'legacy_import_failed': False, 'canonical_ok': False, 'symbols': []}
    try:
        importlib.import_module(legacy_name)
    except ModuleNotFoundError:
        entry['legacy_import_failed'] = True
    try:
        new = importlib.import_module(new_name)
        entry['canonical_ok'] = True
        for name in names:
            entry['symbols'].append({'symbol': name, 'present': hasattr(new, name)})
    except ModuleNotFoundError:
        pass
    checks.append(entry)
for legacy_name, new_name, names in live:
    entry = {'legacy': legacy_name, 'new': new_name, 'retired': False,
             'same_objects': []}
    legacy = importlib.import_module(legacy_name)
    new = importlib.import_module(new_name)
    for name in names:
        entry['same_objects'].append({'symbol': name,
                                      'same_object': getattr(legacy, name) is getattr(new, name)})
    checks.append(entry)
print(json.dumps(checks))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["ATLAS_RETIRED_PAIRS"] = json.dumps(PYTHON_RETIRED_PAIRS)
    env["ATLAS_IDENTITY_PAIRS"] = json.dumps(PYTHON_IDENTITY_PAIRS)
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, text=True, capture_output=True)
    if proc.returncode:
        out["errors"].append(f"identity probe failed: {proc.stderr.strip()[:500]}")
    else:
        try:
            checks = json.loads(proc.stdout)
            out["details"]["checks"] = checks
            for x in checks:
                if x.get("retired"):
                    if not x["legacy_import_failed"]:
                        out["errors"].append(
                            f"retired path {x['legacy']} is importable again（必须保持退役）")
                    if not x["canonical_ok"]:
                        out["errors"].append(f"canonical module {x['new']} is not importable")
                    for s in x.get("symbols", []):
                        if not s["present"]:
                            out["errors"].append(
                                f"{x['new']}::{s['symbol']} missing（真身必须带着原符号）")
                else:
                    for s in x.get("same_objects", []):
                        if not s["same_object"]:
                            out["errors"].append(
                                f"{x['legacy']}::{s['symbol']} is not identical to {x['new']}")
        except json.JSONDecodeError as exc:
            out["errors"].append(f"identity probe returned invalid JSON: {exc}")
    out["ok"] = not out["errors"]
    return out


def _rust_public_paths(crate: Path) -> tuple[list[str], list[str]]:
    lib = crate / "src" / "lib.rs"
    if not lib.is_file():
        # Binary-only packages expose no crate library public path to audit.
        return [], []
    text = lib.read_text(encoding="utf-8", errors="replace")
    modules = re.findall(r"^\s*pub\s+mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", text, re.M)
    errors: list[str] = []
    for module in modules:
        if not ((crate / "src" / f"{module}.rs").is_file() or (crate / "src" / module / "mod.rs").is_file()):
            errors.append(f"{crate.name}: public module `{module}` has no source file")
    return modules, errors


def check_rust_public_paths() -> dict[str, Any]:
    out = result("rust_crate_public_paths")
    cargo = ROOT / "Cargo.toml"
    text = cargo.read_text(encoding="utf-8")
    members = re.findall(r'"(crates/[^"]+)"', text)
    paths: dict[str, list[str]] = {}
    for member in members:
        crate = ROOT / member
        modules, errors = _rust_public_paths(crate)
        paths[member] = modules
        out["errors"].extend(errors)
        if not (crate / "Cargo.toml").is_file():
            out["errors"].append(f"workspace member missing Cargo.toml: {member}")
    out["details"]["crates"] = paths
    out["ok"] = not out["errors"]
    return out


def check_backend_paths() -> dict[str, Any]:
    out = result("backend_manifest_paths")
    manifests: list[dict[str, Any]] = []
    for path in sorted((ROOT / "backends").glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            out["errors"].append(f"{path.relative_to(ROOT)}: invalid JSON: {exc}")
            continue
        transport = data.get("transport", {})
        command = transport.get("command", [])
        resolved: list[str] = []
        for item in command[1:] if isinstance(command, list) else []:
            candidate = ROOT / item
            resolved.append(str(candidate.relative_to(ROOT)) if candidate.is_file() else f"MISSING:{item}")
            if not candidate.is_file():
                out["errors"].append(f"{path.relative_to(ROOT)}: command path does not exist: {item}")
        if transport.get("kind") == "internal" and not isinstance(transport.get("handler"), str):
            out["errors"].append(f"{path.relative_to(ROOT)}: internal transport has no handler")
        manifests.append({"path": str(path.relative_to(ROOT)), "id": data.get("id"), "transport": transport.get("kind"), "resolved_command": resolved})
    if not manifests:
        out["errors"].append("backends/: no manifest files")
    out["details"]["manifests"] = manifests
    out["ok"] = not out["errors"]
    return out


def check_cli_collections(binary: Path) -> dict[str, Any]:
    out = result("component_index_catalog_collections")
    def run(args: list[str]) -> Any:
        proc = subprocess.run([str(binary), *args], cwd=ROOT, text=True, capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr.strip()[:500])
        return json.loads(proc.stdout)
    try:
        catalog = run(["component", "catalog", "--json"])
        index = run(["component", "index", "--json"])
        c = {x["id"]: x for x in catalog.get("components", [])}
        i = {x["id"]: x for x in index.get("components", [])}
        c_ops = {op["id"] for item in c.values() for op in item.get("operations", [])}
        i_ops = {op for item in i.values() for op in item.get("ports", {})}
        out["details"] = {"catalog_components": len(c), "index_components": len(i), "catalog_operations": len(c_ops), "index_operations": len(i_ops)}
        if set(c) != set(i):
            out["errors"].append("component index/catalog component sets differ")
        if c_ops != i_ops:
            out["errors"].append("component index/catalog operation sets differ")
    except (OSError, RuntimeError, json.JSONDecodeError, KeyError) as exc:
        out["errors"].append(f"component collection probe failed: {exc}")
    out["ok"] = not out["errors"]
    return out


def run_command_check(name: str, command: list[str]) -> dict[str, Any]:
    out = result(name)
    proc = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    out["details"] = {"command": command, "returncode": proc.returncode, "stdout": proc.stdout[-1000:], "stderr": proc.stderr[-1000:]}
    if proc.returncode:
        out["errors"].append(f"command failed with exit {proc.returncode}")
    out["ok"] = not out["errors"]
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "target/debug/atlas")
    parser.add_argument("--skip-rust", action="store_true", help="skip cargo schema snapshot test")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    binary = args.binary if args.binary.is_absolute() else ROOT / args.binary
    checks = [check_python_structure(), check_python_identity(), check_rust_public_paths(), check_backend_paths(), check_cli_collections(binary)]
    if not args.skip_rust:
        checks.append(run_command_check("schema_snapshot", ["cargo", "test", "-p", "atlas-cli", "--test", "schema_snapshot"]))
    report = {"schema": "atlas.physical_migration_report/1", "ok": all(x["ok"] for x in checks), "checks": checks}
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        report_path = args.report if args.report.is_absolute() else ROOT / args.report
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
