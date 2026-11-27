"""Derive parameter units from a model's own GGUF declaration.

No layer number, tensor name or model family is hard-coded here: the tensor
names come from the GGUF index, and the role grouping comes from the existing
generic pattern table in :mod:`atlas_runtime.weights`. The resulting
`atlas.unit/1` declarations are data; the same function works for Clover and
Bonsai (and any other GGUF with the same container).
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .weights import read_gguf_index, resolve_structure, source_from_path, structure_to_declaration
from .contract.generated import schema_id

SCHEMA_UNIT = schema_id("unit")


def _model_id(path: str, declaration: Dict[str, Any]) -> str:
    stat = os.stat(path)
    name = declaration.get("name") or Path(path).name
    return "%s|%s|%d|%d" % (
        name,
        declaration.get("class", "weights:?"),
        stat.st_size,
        int(stat.st_mtime_ns),
    )


def declaration(path: str) -> Dict[str, Any]:
    """Return the model-declared structure, including role → tensor names."""
    source = source_from_path(path)
    structure = resolve_structure(source)
    return structure_to_declaration(structure)


def tensor_shapes(path: str) -> Dict[str, List[int]]:
    _meta, tensors, _start = read_gguf_index(path)
    return {name: [int(v) for v in dims] for name, (_kind, dims, _off) in tensors.items()}


def model_identity(path: str, decl: Optional[Dict[str, Any]] = None) -> str:
    decl = decl or declaration(path)
    return _model_id(path, decl)


def _unit_id(role_key: str) -> str:
    return "unit." + re.sub(r"[^0-9A-Za-z_.-]+", "_", role_key)


def parameter_units(
    path: str,
    roles: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    """Build parameter units from role keys (e.g. ``layer0.attention-like``).

    When ``roles`` is omitted, every declared role with at least one tensor is
    returned. The caller can choose by role key; no model-specific path is
    needed.
    """
    decl = declaration(path)
    role_tensors: Dict[str, List[str]] = decl.get("role_tensors") or {}
    identity = _model_id(path, decl)
    selected = list(roles) if roles is not None else sorted(role_tensors)
    units = []
    for role_key in selected:
        tensors = list(role_tensors.get(role_key) or [])
        if not tensors:
            continue
        layer = None
        match = re.match(r"layer(\d+)\.", role_key)
        if match:
            layer = int(match.group(1))
        units.append(
            {
                "schema": SCHEMA_UNIT,
                "id": _unit_id(role_key),
                "kind": "parameter",
                "label": role_key,
                "region": tensors,
                "input_domain": identity,
                "observation_quantity": "parameter.norm",
                "observation_unit": "scalar",
                "boundary": {
                    "in_ports": [],
                    "out_ports": [],
                    "upstream_units": [],
                    "downstream_units": [],
                    "bypasses": [],
                    "bypass_undeclared": False,
                },
                "meta": {
                    "role": role_key,
                    "layer": layer,
                    "architecture": decl.get("class"),
                    "tensor_count": len(tensors),
                    "role_params": (decl.get("role_params") or {}).get(
                        role_key.split(".", 1)[-1].split("#", 1)[0]
                    ),
                    "declared_from": "gguf-index",
                    "identity_basis": "name|class|size|mtime_ns",
                },
            }
        )
    return units


def first_2d_tensor(path: str, tensors: Iterable[str]) -> Optional[str]:
    """Pick the smallest model-declared 2-D tensor from a role.

    Size is only a resource choice; the tensor name and role still come from
    the model declaration.
    """
    shapes = tensor_shapes(path)
    candidates = []
    for name in tensors:
        shape = shapes.get(name)
        if shape and len(shape) == 2:
            candidates.append((int(shape[0]) * int(shape[1]), name))
    return min(candidates)[1] if candidates else None


def vector_frame(path: str, tensor: str) -> str:
    """Frame of row vectors from a model-declared tensor."""
    return "%s/%s/rows" % (model_identity(path), tensor)


def parameter_norm_request(
    path: str,
    unit: Dict[str, Any],
    *,
    quantity: str = "parameter.norm",
) -> Dict[str, Any]:
    stat = os.stat(path)
    return {
        "schema": schema_id("backend_request"),
        "backend": "gguf-parameter",
        "quantity": quantity,
        "pathway": "gguf",
        "model": {
            "id": unit.get("input_domain", ""),
            "uri": path,
            "format": "gguf",
            "meta": {
                "role": (unit.get("meta") or {}).get("role"),
                "tensors": list(unit.get("region") or []),
                "size": stat.st_size,
                "mtime_ns": int(stat.st_mtime_ns),
            },
        },
        "unit": "scalar",
        "params": {
            "operation": "norm",
            "tensors": list(unit.get("region") or []),
            "role": (unit.get("meta") or {}).get("role"),
        },
    }


def vector_cos_request(
    path: str,
    unit: Dict[str, Any],
    *,
    tensor: str,
    rows: List[int],
    other_tensor: Optional[str] = None,
    other_rows: Optional[List[int]] = None,
) -> Dict[str, Any]:
    if len(rows) != 2:
        raise ValueError("vector.cos 需要恰好两个 row 索引")
    other: Dict[str, Any] = {}
    if other_tensor is not None:
        if not other_rows or len(other_rows) != 2:
            raise ValueError("other_tensor 需要 other_rows 两个索引")
        other = {
            "other_tensor": other_tensor,
            "other_rows": other_rows,
            "other_frame": vector_frame(path, other_tensor),
        }
    return {
        "schema": schema_id("backend_request"),
        "backend": "gguf-parameter",
        "quantity": "vector.cos",
        "pathway": "gguf",
        "model": {
            "id": unit.get("input_domain", ""),
            "uri": path,
            "format": "gguf",
            "meta": {
                "role": (unit.get("meta") or {}).get("role"),
                "tensor": tensor,
                "rows": rows,
            },
        },
        "unit": "cosine",
        "params": {
            "operation": "cos",
            "tensor": tensor,
            "rows": rows,
            "frame": vector_frame(path, tensor),
            **other,
        },
    }
