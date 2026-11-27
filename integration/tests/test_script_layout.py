"""Regression tests for the stable scripts layout and compatibility entrypoints."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stable_scripts_have_category_paths_and_repo_root():
    envelope = load(SCRIPTS / "probe" / "envelope_component_probe.py", "envelope_probe")
    unit = load(SCRIPTS / "verify" / "unit_e2e_probe.py", "unit_probe")
    assert envelope.ROOT == ROOT
    assert unit.ROOT == ROOT
    assert (ROOT / "schemas" / "atlas.evidence_assessment.schema.json").is_file()
    assert (ROOT / "schemas" / "atlas.unit.schema.json").is_file()


def test_legacy_paths_are_thin_runpy_wrappers():
    for legacy, target in (
        (SCRIPTS / "envelope_component_probe.py", "probe/envelope_component_probe.py"),
        (SCRIPTS / "unit_e2e_probe.py", "verify/unit_e2e_probe.py"),
    ):
        tree = ast.parse(legacy.read_text(encoding="utf-8"))
        assert sum(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                   for node in ast.walk(tree)) == 0
        source = legacy.read_text(encoding="utf-8")
        assert "runpy.run_path" in source
        assert target.split("/")[-1] in source


def test_existing_e2e_test_imports_relocated_probe():
    source = (ROOT / "integration" / "tests" / "test_envelope_e2e.py").read_text(encoding="utf-8")
    assert '"probe" / "envelope_component_probe.py"' in source
