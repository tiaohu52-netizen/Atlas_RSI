"""Installed and bundled read-only projections for forward observations."""
import ast
from functools import cache
from importlib import import_module
from importlib.util import find_spec
import json
from pkgutil import iter_modules

from ..extensions import installed

ENTRY_POINTS = "atlas.forward_projections"


def _bundled_names():
    return {entry.name for entry in iter_modules(__path__) if not entry.name.startswith("_")}


def _declaration_value(node):
    """Read a declared value without importing the implementation.

    output_schema = schema_id("partition_odds") is a call, not a literal, so the
    generated contract table resolves it; dropping it would report the projection
    as having no output schema at all.
    """
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        pass
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "schema_id" and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)):
        from ..contract.generated import schema_id
        return schema_id(node.args[0].value)
    raise ValueError("declaration value is neither a literal nor a schema_id call")


def _source_metadata(module):
    spec = find_spec(module)
    source_reader = getattr(spec.loader, "get_source", None) if spec else None
    text = source_reader(module) if source_reader else None
    if text is None:
        return {}
    fields = {}
    for statement in ast.parse(text).body:
        if not isinstance(statement, ast.Assign):
            continue
        for target in statement.targets:
            if isinstance(target, ast.Name) and target.id in ("output_schema", "projection_metadata"):
                try:
                    fields[target.id] = _declaration_value(statement.value)
                except (ValueError, TypeError):
                    pass
    metadata = fields.get("projection_metadata", {})
    return {**metadata, "output_schema": fields.get("output_schema")} if isinstance(metadata, dict) else {}


def inventory():
    """Read method declarations without importing projection implementations."""
    entries = installed(ENTRY_POINTS)
    builtin = _bundled_names()
    rows = []
    for name in sorted(builtin | entries.keys()):
        module = f"{__name__}.{name}" if name in builtin else entries[name].value
        row = {"name": name, "module": module, "status": "declared"}
        try:
            if name in builtin and name in entries:
                raise ValueError(f"forward projection name already in use: {name!r}")
            if name in builtin:
                metadata = _source_metadata(module)
            else:
                dist = getattr(entries[name], "dist", None)
                text = dist.read_text("atlas_forward_projections.json") if dist else None
                declarations = json.loads(text) if text else {}
                if not isinstance(declarations, dict):
                    raise ValueError("projection distribution metadata must be an object")
                metadata = declarations.get(name, {})
            if not isinstance(metadata, dict):
                raise ValueError("projection metadata must be an object")
            row["declaration"] = metadata
            if not isinstance(metadata.get("output_schema"), str) or not metadata["output_schema"].strip():
                row["reason"] = "No output schema was declared in discovery metadata."
        except (ValueError, TypeError, OSError, SyntaxError, ImportError) as exc:
            row.update(status="unavailable", reason=str(exc))
        rows.append(row)
    return rows


def projection_key(specification):
    """Keep the argument order seen by a projector."""
    return json.dumps(specification, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@cache
def resolve(name):
    entries = installed(ENTRY_POINTS)
    builtin = _bundled_names()
    if name in entries and name in builtin:
        raise ValueError(f"forward projection name already in use: {name!r}")
    if name in builtin:
        return import_module(f"{__name__}.{name}").project
    if name in entries:
        return entries[name].load()
    raise NotImplementedError(f"forward projection {name!r} is not installed")

