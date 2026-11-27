"""Regression checks for explicit schema-validator degradation."""
from __future__ import annotations

import atlas_runtime.schema as schema


def test_validate_reports_missing_jsonschema(monkeypatch):
    monkeypatch.setattr(schema, "HAVE_JSONSCHEMA", False)
    schema._validator.cache_clear()
    assert schema.validate("bundle", {}) == [
        "validator-unavailable: jsonschema 未安装，schema 层未执行"
    ]


def test_validate_root_reports_missing_jsonschema(monkeypatch):
    monkeypatch.setattr(schema, "HAVE_JSONSCHEMA", False)
    schema._root_validator.cache_clear()
    kind = next(iter(schema.ROOT_SCHEMA_IDS))
    assert schema.validate_root(kind, {}) == [
        "validator-unavailable: jsonschema 未安装，root schema 层未执行"
    ]
