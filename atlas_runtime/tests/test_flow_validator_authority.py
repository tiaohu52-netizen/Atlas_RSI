"""The plan schema self-check uses the standard JSON Schema validator lazily."""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FLOW_PATH = ROOT / "atlas_runtime" / "flow.py"


def load_flow_without_model_dependencies(monkeypatch):
    module_name = "atlas_runtime._flow_validator_test"
    spec = importlib.util.spec_from_file_location(module_name, FLOW_PATH)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    for name in ("intervention", "ir_eval", "tensor_capture", "tokenview"):
        monkeypatch.setitem(sys.modules, "atlas_runtime." + name, types.ModuleType(name))
    commands = types.ModuleType("atlas_runtime.commands")
    trainer = types.ModuleType("atlas_runtime.commands.train_selfdirect")
    trainer.build_batches = None
    trainer.corpus_fingerprint = None
    trainer.load_chapters = None
    monkeypatch.setitem(sys.modules, "atlas_runtime.commands", commands)
    monkeypatch.setitem(sys.modules, "atlas_runtime.commands.train_selfdirect", trainer)
    spec.loader.exec_module(module)
    return module


def test_flow_does_not_import_jsonschema_at_module_level():
    tree = ast.parse(FLOW_PATH.read_text(encoding="utf-8"))
    module_imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert all("jsonschema" not in ast.unparse(node) for node in module_imports)


def test_schema_validation_uses_supplied_schema(monkeypatch, tmp_path):
    flow = load_flow_without_model_dependencies(monkeypatch)
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(json.dumps({"type": "object", "required": ["ok"]}), encoding="utf-8")

    flow.validate_plan_schema({"ok": True}, str(schema_path))

    with pytest.raises(Exception):
        flow.validate_plan_schema({}, str(schema_path))
