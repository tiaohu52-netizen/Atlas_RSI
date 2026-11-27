"""Run Atlas's PR checks against a Git base. The checkout is the code under test."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from check_doc_links import ROOT, check_links
from pr_backend import run_profiles

PYTHON_TRIGGER_PREFIXES = (
    "atlas_runtime/",
    "python/",
    "scripts/",
    "integration/",
    "examples/",
    "discipline/",
    "schemas/",
    "ir/",
    ".github/workflows/",
)
NATIVE_TRIGGER_PREFIXES = (
    "crates/",
    "schemas/",
    "ir/",
    "backends/",
    "patterns/",
    "data/",
    "discipline/",
    "scripts/",
    "fixtures/",
    ".cargo/",
    ".github/workflows/",
)
NATIVE_TRIGGER_FILES = {"Cargo.toml", "Cargo.lock"}

FORBIDDEN_TRACKED_PREFIXES = (
    "work/",
    ".venv/",
    "venv/",
    ".atlas-bin/",
    ".dsh-project-memory/",
    ".codeartsdoer/",
    ".security/",
    ".zwork/",
    "target/",
)
HYGIENE_ALLOWLIST = {
    "scripts/pr_review.py",
    "integration/tests/test_pr_review.py",
    "integration/tests/test_scripts_no_legacy_home.py",
}
HYGIENE_PATTERNS = (
    ("windows_user_path", re.compile(r"(?:^|[^A-Za-z0-9_])[A-Za-z]:[/\\]Users[/\\][^/\\\s\"']+")),
    ("local_atlas_drive_path", re.compile(r"(?:^|[^A-Za-z0-9_])[A-Za-z]:[/\\]Atlas(?:[/\\]|$)", re.IGNORECASE)),
    ("local_models_drive_path", re.compile(r"(?:^|[^A-Za-z0-9_])[A-Za-z]:[/\\](?:models|experiments|root)[/\\]")),
    ("legacy_home_dir", re.compile(r"/public/home/[^/\s\"']+/")),
    ("unix_user_home", re.compile(r"(?<![A-Za-z0-9])/(?:home|Users)/[^/\s\"']+/")),
    ("legacy_private_root", re.compile(r"/root/(?:private_data|autodl-tmp)/")),
)
HYGIENE_SKIP_EXT = {
    ".gguf", ".bin", ".png", ".jpg", ".jpeg", ".ico", ".exe", ".dll", ".pyd", ".so", ".dylib", ".zip", ".gz",
}

CORE_PYTHON_UNITTEST_MODULES = (
    "integration.tests.test_pr_review",
    "integration.tests.test_doc_links",
    "integration.tests.test_packaging_contract",
    "integration.tests.test_scripts_no_legacy_home",
    "integration.tests.test_script_layout",
    "integration.tests.test_discipline",
    "integration.tests.test_protocol_single_source",
    "integration.tests.test_shipped_formula_sources",
)


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "-c", "core.safecrlf=false", *args], cwd=ROOT)


def _needs_python(changed: list[str], *, run_native: bool, full_check: bool) -> bool:
    if run_native or full_check:
        return True
    return any(
        path.endswith(".py") or path.startswith(PYTHON_TRIGGER_PREFIXES)
        for path in changed
    )


def _needs_native(changed: list[str], *, run_native: bool, full_check: bool) -> bool:
    if run_native or full_check:
        return True
    return any(
        path in NATIVE_TRIGGER_FILES
        or path.endswith((".rs", ".toml"))
        or path.startswith(NATIVE_TRIGGER_PREFIXES)
        for path in changed
    )


def review_plan(base_revision: str, *, run_native: bool = False, full_check: bool = False) -> dict:
    base = git("rev-parse", "--verify", "--end-of-options", f"{base_revision}^{{commit}}").decode().strip()
    checkout = git("rev-parse", "HEAD").decode().strip()
    paths = git("diff", "--name-only", "-z", "--no-renames", base, "--")
    paths += git("ls-files", "--others", "--exclude-standard", "-z")
    changed = sorted({os.fsdecode(path) for path in paths.split(b"\0") if path})
    checks = ["documentation", "portability_hygiene"]
    native = _needs_native(changed, run_native=run_native, full_check=full_check)
    if _needs_python(changed, run_native=native, full_check=full_check):
        checks.append("python_discipline")
    if native:
        checks.extend(("native_tests", "generated_contract", "backend_profiles"))
    return {
        "base": base,
        "checkout": checkout,
        "dirty": bool(git("status", "--porcelain=v1", "-z")),
        "changed_paths": changed,
        "checks": [{"id": check, "status": "pending"} for check in checks],
    }


def run_command(command, env: dict, *, capture: bool = False, cwd=ROOT) -> str | None:
    command = [str(part) for part in command]
    print(subprocess.list2cmdline(command), file=sys.stderr, flush=True)
    result = subprocess.run(
        command, cwd=cwd, env=env, check=True, encoding="utf-8",
        stdout=subprocess.PIPE if capture else sys.stderr,
    )
    return result.stdout


def review_docs() -> dict:
    links = check_links(ROOT, portable_only=True)
    for missing in links["missing"]:
        print(f"MISSING {missing['from']} -> {missing['target']}", file=sys.stderr)
    for local in links["localResources"]:
        print(f"NON_PORTABLE {local['from']} -> {local['target']}", file=sys.stderr)
    print(
        f"{links['markdownFiles']} Markdown files, {len(links['missing'])} missing, "
        f"{len(links['localResources'])} non-portable links",
        file=sys.stderr,
    )
    if links["missing"] or links["localResources"]:
        raise ValueError(
            f"{len(links['missing'])} missing and {len(links['localResources'])} non-portable repository links"
        )
    return {"markdown_files": links["markdownFiles"], "workspace_only_links": 0}


def review_portability_hygiene(changed: list[str]) -> dict:
    tracked = [os.fsdecode(p) for p in git("ls-files", "-z").split(b"\0") if p]
    forbidden = [p for p in tracked if p.startswith(FORBIDDEN_TRACKED_PREFIXES)]
    candidates = sorted(set(changed or tracked))
    leaks: list[dict] = []
    for rel in candidates:
        if rel in HYGIENE_ALLOWLIST:
            continue
        path = ROOT / rel
        if not path.is_file() or path.suffix.lower() in HYGIENE_SKIP_EXT:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for kind, pattern in HYGIENE_PATTERNS:
                if pattern.search(line):
                    leaks.append({"path": rel, "line": lineno, "kind": kind})
                    break
    if forbidden or leaks:
        for item in leaks[:20]:
            print(f"HYGIENE {item['kind']} {item['path']}:{item['line']}", file=sys.stderr)
        for item in forbidden[:20]:
            print(f"FORBIDDEN_TRACKED {item}", file=sys.stderr)
        raise ValueError(f"{len(forbidden)} forbidden tracked paths, {len(leaks)} local/private path leaks")
    return {"scanned_files": len(candidates), "forbidden_tracked": 0, "path_leaks": 0}


def review_python(changed: list[str], env: dict) -> dict:
    from py_standard_gate import main as py_gate_main

    for path in changed:
        source = ROOT / path
        if source.suffix == ".py" and source.is_file():
            compile(source.read_bytes(), path, "exec")
    with redirect_stdout(sys.stderr):
        if py_gate_main(["--root", str(ROOT)]):
            raise ValueError("Python discipline check failed")
    run_command(
        [sys.executable, "-B", "scripts/acceptance_gate.py", "--after", "discipline/acceptance_debt_active.json"],
        env,
    )
    run_command([sys.executable, "-B", "-m", "unittest", *CORE_PYTHON_UNITTEST_MODULES], env)
    return {"unittest_modules": len(CORE_PYTHON_UNITTEST_MODULES)}


def review_generated_contract(atlas: Path, env: dict) -> dict:
    run_command([atlas, "tool", "gen_python_contract", "--check"], env)
    run_command(
        [sys.executable, "-B", "-m", "unittest", "integration.tests.test_acceptance_gate", "integration.tests.test_python_standard"],
        env,
    )
    doctor_raw = run_command([atlas, "capability", "doctor", "--json"], env, capture=True)
    doctor = json.loads(doctor_raw or "{}")
    if not doctor.get("ok"):
        raise ValueError(f"capability doctor reported ok={doctor.get('ok')!r}")
    rules_raw = run_command([atlas, "check", "--list-rules", "--json"], env, capture=True)
    rules = json.loads(rules_raw or "{}")
    rule_count = len(rules.get("rules", rules if isinstance(rules, list) else []))
    if rule_count == 0:
        raise ValueError("atlas check --list-rules returned zero rules")
    return {"capability_doctor_ok": True, "check_rules": rule_count}


def review_backends(atlas, args: argparse.Namespace, env: dict) -> dict:
    profiles = args.backend_profile or [ROOT / "fixtures" / "pr_review" / "portable.json"]
    evidence = None
    if args.evidence_dir is not None:
        args.evidence_dir.mkdir(parents=True, exist_ok=True)
        evidence = Path(tempfile.mkdtemp(prefix="run-", dir=args.evidence_dir))
    return run_profiles(atlas, profiles, env, evidence, run_command)


def record_check(check: dict, action) -> None:
    try:
        result = action()
    except (OSError, KeyError, TypeError, ValueError, SyntaxError, json.JSONDecodeError, subprocess.CalledProcessError) as exc:
        check.update(status="failed", reason=str(exc))
    else:
        check["status"] = "passed"
        if isinstance(result, dict):
            check["details"] = result
            if any(row["status"] == "failed" for row in result.get("cases", [])):
                check["status"] = "failed"


def run_review(report: dict, args: argparse.Namespace, scratch: Path) -> None:
    out = scratch / "bin"
    atlas = out / ("atlas.exe" if os.name == "nt" else "atlas")
    build_env = dict(os.environ, ATLAS_WORK=str(scratch), ATLAS_STORE=str(scratch / "store"),
                     PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    build_env.setdefault("ATLAS_PYTHON", sys.executable)
    for name in ("ATLAS_BIN", "ATLAS_ROOT", "ATLAS_RUNTIME_ROOT", "ATLAS_WORKER", "ATLAS_BACKENDS"):
        build_env.pop(name, None)
    env = dict(build_env, ATLAS_BIN=str(atlas), ATLAS_ROOT=str(ROOT))
    backend_env = dict(os.environ, ATLAS_BIN=str(atlas), ATLAS_WORK=str(scratch),
                       ATLAS_STORE=str(scratch / "store"), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    backend_env.setdefault("ATLAS_ROOT", str(ROOT))
    backend_env.setdefault("ATLAS_PYTHON", sys.executable)
    build = [sys.executable, "-B", "scripts/build_atlas.py", "--cold", "--test",
             "--test-profile", args.test_profile, "--out-dir", out, "--protect-dir", scratch / "protected"]
    if args.binutils:
        build.extend(("--binutils", args.binutils))

    actions = {
        "documentation": review_docs,
        "portability_hygiene": lambda: review_portability_hygiene(report["changed_paths"]),
        "python_discipline": lambda: review_python(report["changed_paths"], build_env),
        "native_tests": lambda: run_command(build, build_env),
        "generated_contract": lambda: review_generated_contract(atlas, env),
        "backend_profiles": lambda: review_backends(atlas, args, backend_env),
    }
    native_status = "not_run"
    for check in report["checks"]:
        check_id = check["id"]
        if check_id in ("native_tests", "generated_contract", "backend_profiles") and args.static_only:
            check.update(status="not_run", reason="static-only run")
            continue
        if check_id in ("generated_contract", "backend_profiles") and native_status != "passed":
            check.update(status="not_run", reason="native build or tests failed")
            continue
        record_check(check, actions[check_id])
        if check_id == "native_tests":
            native_status = check["status"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="HEAD", help="Compare this commit with the current checkout.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="List checks without executing them.")
    mode.add_argument("--static-only", action="store_true", help="Run documentation, hygiene, and Python checks.")
    mode.add_argument("--backend-only", action="store_true", help="Run backend profiles with an existing Atlas binary.")
    parser.add_argument("--full-check", action="store_true", help="Run every check even if no paths differ from --base.")
    parser.add_argument("--atlas-bin", type=Path, help="Existing Atlas executable for --backend-only.")
    parser.add_argument("--backend-profile", type=Path, action="append", default=[],
                        help="Atlas requests and expected readings. Repeat to run multiple profiles.")
    parser.add_argument("--evidence-dir", type=Path, help="Retain raw Atlas outputs in a new run subdirectory.")
    parser.add_argument("--test-profile", choices=("fast", "core", "full"),
                        help="Native test scope for source reviews.")
    parser.add_argument("--binutils", type=Path, help="Native tools for a Windows GNU build.")
    parser.add_argument("--report", type=Path, help="Also write the JSON report to this path.")
    args = parser.parse_args()
    if args.atlas_bin is not None and not args.backend_only:
        parser.error("--atlas-bin requires --backend-only")
    args.backend_profile = [path.resolve() for path in args.backend_profile]
    run_native = bool(args.backend_profile or args.test_profile or args.full_check)
    args.test_profile = args.test_profile or "core"
    if args.evidence_dir is not None:
        args.evidence_dir = args.evidence_dir.resolve()
    if args.binutils is not None:
        args.binutils = args.binutils.resolve()
    try:
        if args.backend_only:
            binary = args.atlas_bin or os.environ.get("ATLAS_BIN") or shutil.which("atlas")
            if not binary:
                raise ValueError("Supply --atlas-bin or make atlas available on PATH")
            atlas = Path(binary).resolve()
            env = dict(os.environ, ATLAS_BIN=str(atlas), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
            check = {"id": "backend_profiles"}
            report = {"mode": "backend_only", "atlas_bin": str(atlas), "checks": [check]}
            record_check(check, lambda: review_backends(atlas, args, env))
        else:
            report = review_plan(args.base, run_native=run_native, full_check=args.full_check)
            if any(check["id"] == "native_tests" for check in report["checks"]):
                report["native_test_profile"] = args.test_profile
        if not args.plan and not args.backend_only:
            with tempfile.TemporaryDirectory(prefix="atlas-pr-") as scratch:
                run_review(report, args, Path(scratch))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        report = {"status": "failed", "reason": str(exc)}
    else:
        statuses = {check["status"] for check in report["checks"]}
        report["status"] = ("failed" if "failed" in statuses else "planned" if args.plan
                            else "partial" if "not_run" in statuses else "passed")
    report["host"] = {"os": platform.system(), "arch": platform.machine(), "python": platform.python_version()}
    rendered = json.dumps(report, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
