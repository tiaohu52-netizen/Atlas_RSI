"""Language-neutral ComponentIndex JSON reader/writer and source checks."""
from __future__ import annotations
from .. import data_tables

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping

from ..schema import ROOT_SCHEMA_IDS, validate_root

SCHEMA = ROOT_SCHEMA_IDS["component_index"]
_ALLOWED_LEVELS = data_tables.ref("protocol_tables", "component_index._allowed_levels", kind="set")

__all__ = data_tables.ref("protocol_tables", "component_index.__all__", kind="list")


def read_index(path: str | Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        value = json.load(fh)
    errors = validate_index(value)
    if errors:
        raise ValueError("invalid ComponentIndex: " + "; ".join(errors))
    return value


def write_index(index: Mapping[str, Any], path: str | Path) -> None:
    errors = validate_index(index)
    if errors:
        raise ValueError("invalid ComponentIndex: " + "; ".join(errors))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")


def validate_root_index(index: Mapping[str, Any]) -> List[str]:
    """Validate the full Rust-owned ComponentIndex shape."""
    return validate_root("component_index", index)


def validate_index(index: Mapping[str, Any]) -> List[str]:
    errors: List[str] = []
    if index.get("schema") != SCHEMA:
        errors.append("schema_mismatch")
    records = index.get("records")
    if not isinstance(records, list):
        return errors + ["records_missing"]
    ids = set()
    for record in records:
        if not isinstance(record, Mapping):
            errors.append("record_not_object")
            continue
        rid = record.get("id")
        if not isinstance(rid, str) or not rid:
            errors.append("record_id_missing")
            continue
        if rid in ids:
            errors.append(f"duplicate_record:{rid}")
        ids.add(rid)
        levels = record.get("source_levels") or {}
        if not isinstance(levels, Mapping):
            errors.append(f"source_levels_not_object:{rid}")
            continue
        for level, values in levels.items():
            if level not in _ALLOWED_LEVELS:
                errors.append(f"invalid_source_level:{rid}:{level}")
            if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
                errors.append(f"invalid_source_values:{rid}:{level}")
        ports = record.get("ports") or {}
        if not isinstance(ports, Mapping):
            errors.append(f"ports_not_object:{rid}")
        evidence = record.get("evidence") or []
        if not isinstance(evidence, list) or any(not isinstance(v, str) or not v.strip() for v in evidence):
            errors.append(f"invalid_evidence:{rid}")
    return errors
