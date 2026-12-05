"""Build a relocatable Atlas Agent runtime directory using only the stdlib.

The output contains the native binary, the one Python worker entry, atlas_runtime,
and optionally a host-compatible Python interpreter. Existing output directories are
never overwritten; a staged directory is renamed only after the package is complete.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

# Keep the build tools local when this administrative script runs under python -I.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_dependencies import python_imports
from package_python_runtime import bundle_python, copy_file

ROOT = Path(__file__).resolve().parents[1]


def arguments() -> argparse.Namespace:
    binary = ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-bin", type=Path, default=binary)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--python-home",
        type=Path,
        help="Host-compatible CPython prefix or venv. Its base supplies the interpreter; its own site supplies packages.",
    )
    parser.add_argument(
        "--model-ready", action="store_true",
        help="Include the selected CPython and its site packages, and check the bundled CPU model stack. Defaults to the running Python environment.",
    )
    parser.add_argument("--windows-crt", type=Path,
                        help="Directory of matching Microsoft redistributable CRT DLLs to deploy beside the Windows Python executable.")
    desktop = parser.add_mutually_exclusive_group()
    desktop.add_argument("--desktop-bin", type=Path, help="Windows GUI launcher. Defaults to atlas-desktop.exe next to --atlas-bin on Windows.")
    desktop.add_argument("--headless", action="store_true", help="Build an Agent/CLI-only package without the Windows GUI launcher.")
    parser.add_argument(
        "--with-site-packages",
        action="store_true",
        help="Also copy site-packages. Native packages are only portable to a compatible host.",
    )
    parser.add_argument(
        "--link",
        action="store_true",
        help="Use same-filesystem hard links for local verification; copy when unsupported.",
    )
    return parser.parse_args()


def copy_assets(source: Path, destination: Path, suffixes: set[str], link: bool) -> None:
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError(f"Output must be outside packaged asset directory {source}")
    ignored = {"__pycache__", ".pytest_cache", ".mypy_cache", "tests", "fixtures", "work"}
    for directory, subdirs, files in os.walk(source):
        subdirs[:] = [name for name in subdirs if name not in ignored]
        base = Path(directory)
        for name in files:
            path = base / name
            if path.suffix in suffixes and path.is_file():
                target = destination / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                copy_file(path, target, link)


def binary_version(binary: Path) -> str | None:
    try:
        output = subprocess.check_output(
            [str(binary), "--version"], text=True, encoding="utf-8", errors="replace")
    except (OSError, subprocess.CalledProcessError):
        return None
    return output.strip() or None


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_records(root: Path) -> list[dict[str, object]]:
    records = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        records.append({
            "path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": file_digest(path),
        })
    return records


def retry_sharing(action) -> None:
    # A just-exited interpreter or a file scanner may briefly hold a Windows sharing lock.
    deadline = time.monotonic() + 5
    delay = .05
    while True:
        try:
            action()
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(.5, 2*delay)


def publish(staging: Path, output: Path) -> None:
    def rename():
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        staging.rename(output)
    retry_sharing(rename)


def build(args: argparse.Namespace) -> dict[str, object]:
    binary = args.atlas_bin.resolve()
    if not binary.is_file():
        raise ValueError(f"Atlas binary does not exist: {binary}")
    output = args.out.resolve()
    if output.exists():
        raise ValueError(f"Output already exists; choose a new directory: {output}")
    python_home = args.python_home or (Path(sys.prefix) if args.model_ready else None)
    include_sites = args.with_site_packages or args.model_ready
    if include_sites and not python_home:
        raise ValueError("--with-site-packages requires --python-home")
    if args.windows_crt and (os.name != "nt" or not python_home):
        raise ValueError("--windows-crt requires a Windows Python runtime")
    if args.desktop_bin and os.name != "nt":
        raise ValueError("--desktop-bin currently supports the Windows launcher")
    desktop = None if args.headless or os.name != "nt" else (
        args.desktop_bin or binary.with_name("atlas-desktop.exe")).resolve()
    if desktop is not None and not desktop.is_file():
        raise ValueError(f"Desktop launcher not found: {desktop}. Supply --desktop-bin or choose --headless.")
    if desktop is not None and desktop.samefile(binary):
        raise ValueError("--desktop-bin must be the native desktop launcher")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        # The launcher opens its adjacent CLI by the shipped name even when the
        # supplied build artifact has a staging/test filename.
        entry = ("atlas.exe" if os.name == "nt" else "atlas") if desktop is not None else binary.name
        copy_file(binary, staging / entry, args.link)
        if desktop is not None:
            copy_file(desktop, staging / "atlas-desktop.exe", args.link)
        runtime = staging / "runtime"
        for name in ("python", "atlas_runtime"):
            copy_assets(ROOT / name, runtime / name, {".py", ".json"}, args.link)
        for name in ("requirements.txt", "pyproject.toml", "README.md"):
            shutil.copy2(ROOT / "atlas_runtime" / name, runtime / name)
        for name in ("ir", "schemas"):
            copy_assets(ROOT / name, runtime / name, {".json"}, args.link)
        # Only deployed declarations belong here; nested pattern fixtures
        # are user/test inputs and aren't needed by the structural matcher.
        for name in ("backends", "patterns"):
            directory = runtime / name
            directory.mkdir()
            for asset in sorted((ROOT / name).glob("*.json")):
                copy_file(asset, directory / asset.name, args.link)
        packaged_python = runtime / "python-home" if python_home else None
        python = (bundle_python(python_home, packaged_python, include_sites, args.model_ready, args.link, args.windows_crt)
                  if python_home else None)
        for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
            shutil.copy2(ROOT / name, staging / name)
        docs = staging / "docs"
        docs.mkdir()
        for name in ("README.md", "README_EN.md", "ATLAS.md", "PROTOCOL.md", "AGENTS.md"):
            shutil.copy2(ROOT / name, staging / name)
        for name in ("AGENT_ENVIRONMENT.md", "COOPERATIVE_EDITING.md", "SPECIMEN_LAB.md",
                     "INTERPRETABILITY.md", "RESEARCH_CAPABILITIES.md", "PR_REVIEW.md"):
            shutil.copy2(ROOT / "docs" / name, docs / name)
        examples = staging / "examples"
        examples.mkdir()
        for name in ("cooperative_edit.py", "cooperative-tinystories.json", "autonomous_models.py",
                     "compose-onnx.json", "architecture_studies.py", "study_architecture_surfaces.py", "study_mtp_probabilities.py"):
            shutil.copy2(ROOT / "examples" / name, examples / name)
        evidence = Path("fixtures/specimen_lab/evidence")
        (staging / evidence).mkdir(parents=True)
        for name in ("active-model-study.json", "architecture-surfaces.json"):
            shutil.copy2(ROOT / evidence / name, staging / evidence / name)
        quickstart = staging / "fixtures/quickstart"
        quickstart.mkdir(parents=True)
        for name in ("card.json", "evidence.json"):
            shutil.copy2(ROOT / "fixtures/quickstart" / name, quickstart / name)
        shutil.copytree(ROOT / "integrations", staging / "integrations")
        installers = staging / "scripts"
        installers.mkdir()
        shutil.copy2(ROOT / "scripts" / "install_agent_skills.py",
                     installers / "install_agent_skills.py")
        manifest = {
            "format": "atlas-agent-package",
            "format_version": 1,
            "atlas_version": binary_version(binary),
            "license": "Apache-2.0",
            "platform": sys.platform,
            "machine": platform.machine(),
            "desktop_entry": "atlas-desktop.exe" if desktop is not None else None,
            "model_profile": "torch_cpu_verified" if args.model_ready else "custom" if include_sites else "core",
            "runtime_resources": {
                "backend_registry": "runtime/backends", "structure_patterns": "runtime/patterns",
                "ir": "runtime/ir", "schemas": "runtime/schemas",
            },
            "python_included": bool(python_home),
            "site_packages_included": bool(include_sites),
            "python": python,
            "direct_python_imports": python_imports(runtime, packaged_python),
            "caller_inputs": {
                "model_weights_and_tokenizer": "Selected per research model. Model-specific custom code and optional tokenizer libraries may be required.",
                "evaluation_data": "Supplied per measurement.",
                "llama_cpp_perplexity": {"executable_env": "ATLAS_LLAMA_PERPLEXITY"},
                "ternary_gguf_engine": {"python_import": "loader", "directory_env": "ATLAS_ENGINE_DIR"},
                "archify_export_schemas": {"directory_env": "ATLAS_ARCHIFY_ROOT", "used_by": "export_flow_archify"},
                "source_audit_tools": "Development-only commands inspect the selected Atlas source tree and its rules.",
                "device_runtime": "Selected hardware and its compatible driver.",
            },
            "third_party_backend_boundary": "The module inventory covers direct source imports. The probes in python.verified record executed capabilities.",
            "entry": entry,
            "files": file_records(staging),
        }
        (staging / "package.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        publish(staging, output)
        return {
            "out": str(output),
            "files": len(manifest["files"]),
            "python_included": manifest["python_included"],
            "site_packages_included": manifest["site_packages_included"],
            "desktop_entry": manifest["desktop_entry"],
            "model_profile": manifest["model_profile"],
        }
    except BaseException:
        if staging.exists():
            if staging.resolve().parent != output.parent or staging.is_symlink():
                raise RuntimeError(f"Unexpected package staging directory: {staging}")
            retry_sharing(lambda: shutil.rmtree(staging))
        raise


def main() -> None:
    result = build(arguments())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
