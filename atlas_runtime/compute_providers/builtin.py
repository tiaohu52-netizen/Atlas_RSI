"""Built-in open computation providers for three complementary capability families."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from fractions import Fraction
from typing import Any, Dict, List, Mapping

from atlas_runtime.json_pointer import get as json_pointer_get, parts as json_pointer_parts

from .contract import ComputeProvider, ComputeRequest, ComputeResult, ProviderManifest


def _fraction(value: Any) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise ValueError("booleans are not exact rational coordinates")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        return Fraction(value)
    raise ValueError(f"cannot parse exact rational from {value!r}")


def _wire(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _backend(request: ComputeRequest) -> str:
    backend = str(request.params.get("backend") or os.environ.get("ATLAS_OPEN_COMPUTE_BACKEND", "native"))
    if backend not in ("native", "python"):
        raise ValueError(f"unknown open-compute backend {backend!r}; expected native or python")
    return backend


def _tag_backend(result: ComputeResult, backend: str) -> ComputeResult:
    return replace(result, provenance={**result.provenance, "backend": backend})


def _invoke_native(manifest: ProviderManifest, request: ComputeRequest) -> ComputeResult:
    from .native import NativeUnavailable, native_invoke

    try:
        result = native_invoke(request)
    except NativeUnavailable as exc:
        return ComputeResult(
            request.id, manifest.id, request.capability, "needs_backend",
            evidence_level="P4", provenance=request.provenance,
            issues=({"kind": "missing_native_backend", "message": str(exc)},),
        )
    if result.provider_id != manifest.id:
        return ComputeResult(
            request.id, manifest.id, request.capability, "error",
            evidence_level="P4", provenance=request.provenance,
            issues=({"kind": "native_identity_mismatch", "message": result.provider_id},),
        )
    return result


class NonlinearIntervalProvider:
    manifest = ProviderManifest(
        id="atlas.nonlinear.interval",
        version="1.0.0",
        family="nonlinear",
        capabilities=("interval.evaluate",),
        input_schemas=("application/json",),
        output_schema="application/json",
        evidence_level="P1",
        deterministic=True,
        read_only=True,
        authority="provider",
        resources={"device": "cpu", "parallel": 1},
        description="Certified interval evaluation of nonlinear expression DAGs.",
    )

    def invoke(self, request: ComputeRequest) -> ComputeResult:
        if _backend(request) == "native":
            return _invoke_native(self.manifest, request)
        return _tag_backend(self._invoke_python(request), "python")

    def _invoke_python(self, request: ComputeRequest) -> ComputeResult:
        try:
            from mpmath import iv, mp
        except ImportError as exc:
            return ComputeResult(
                request.id, self.manifest.id, request.capability, "needs_backend",
                evidence_level="P4", provenance=request.provenance,
                issues=({"kind": "missing_dependency", "message": str(exc)},),
            )
        expression = request.inputs.get("expression")
        intervals = request.inputs.get("intervals")
        if not isinstance(expression, dict) or not isinstance(intervals, dict):
            return ComputeResult(
                request.id, self.manifest.id, request.capability, "needs_input",
                evidence_level="P4", provenance=request.provenance,
                issues=({"kind": "invalid_input", "message": "expression and intervals are required"},),
            )
        try:
            def interval(raw: Any):
                if not isinstance(raw, (list, tuple)) or len(raw) != 2:
                    raise ValueError("each interval must be a [low, high] pair")
                low = _fraction(raw[0])
                high = _fraction(raw[1])
                if low > high:
                    raise ValueError("interval lower bound exceeds upper bound")
                low_iv = iv.mpf(low.numerator) / iv.mpf(low.denominator)
                high_iv = iv.mpf(high.numerator) / iv.mpf(high.denominator)
                return iv.mpf([low_iv, high_iv])

            bound = {str(name): interval(raw) for name, raw in intervals.items()}

            def evaluate(node: Any):
                if not isinstance(node, dict) or len(node) != 1:
                    raise ValueError("each expression node must have exactly one kind")
                kind, raw = next(iter(node.items()))
                if kind == "const":
                    value = _fraction(raw)
                    return iv.mpf(value.numerator) / iv.mpf(value.denominator)
                if kind == "pi":
                    return iv.pi
                if kind == "symbol":
                    if raw not in bound:
                        raise KeyError(f"unbound symbol {raw!r}")
                    return bound[raw]
                if kind in ("exp", "sqrt", "erf"):
                    if not isinstance(raw, dict):
                        raise ValueError(f"{kind} expects one expression node")
                    value = evaluate(raw)
                    return getattr(iv, kind)(value)
                if kind in ("add", "sub", "mul", "div"):
                    if not isinstance(raw, list) or len(raw) != 2:
                        raise ValueError(f"{kind} expects two expression nodes")
                    left = evaluate(raw[0])
                    right = evaluate(raw[1])
                    if kind == "add":
                        return left + right
                    if kind == "sub":
                        return left - right
                    if kind == "mul":
                        return left * right
                    return left / right
                raise ValueError(f"unknown nonlinear expression kind {kind!r}")

            result = evaluate(expression)
            value = {
                "lower": str(mp.mpf(result.a)),
                "upper": str(mp.mpf(result.b)),
                "width": str(mp.mpf(result.delta)),
                "dps": int(iv.dps),
            }
            return ComputeResult(
                request.id, self.manifest.id, request.capability, "ready", value,
                evidence_level="P1",
                provenance={**request.provenance, "provider": self.manifest.id,
                            "expression_sha256": hashlib.sha256(
                                json.dumps(expression, sort_keys=True).encode("utf-8")
                            ).hexdigest()},
            )
        except (ValueError, KeyError, ArithmeticError) as exc:
            return ComputeResult(
                request.id, self.manifest.id, request.capability, "error",
                evidence_level="P4", provenance=request.provenance,
                issues=({"kind": "invalid_expression", "message": str(exc)},),
            )


class UnstructuredArtifactProvider:
    manifest = ProviderManifest(
        id="atlas.unstructured.artifact",
        version="1.0.0",
        family="unstructured",
        capabilities=("artifact.profile", "json.pointer"),
        input_schemas=("application/json",),
        output_schema="application/json",
        evidence_level="P0",
        deterministic=True,
        read_only=True,
        authority="provider",
        resources={"device": "cpu", "parallel": 1},
        description="Deterministic facts and extraction over inline unstructured artifacts.",
    )

    def invoke(self, request: ComputeRequest) -> ComputeResult:
        if _backend(request) == "native":
            return _invoke_native(self.manifest, request)
        return _tag_backend(self._invoke_python(request), "python")

    def _invoke_python(self, request: ComputeRequest) -> ComputeResult:
        if request.capability == "artifact.profile":
            content = request.inputs.get("content")
            if not isinstance(content, str):
                return ComputeResult(
                    request.id, self.manifest.id, request.capability, "needs_input",
                    evidence_level="P4", provenance=request.provenance,
                    issues=({"kind": "invalid_input", "message": "content must be a string"},),
                )
            raw = content.encode("utf-8")
            value = {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "lines": content.count("\n") + 1 if content else 0,
                "characters": len(content),
            }
            return ComputeResult(request.id, self.manifest.id, request.capability, "ready", value,
                                 evidence_level="P0", provenance=request.provenance)
        if request.capability == "json.pointer":
            if "document" not in request.inputs or "pointer" not in request.inputs:
                return ComputeResult(
                    request.id, self.manifest.id, request.capability, "needs_input",
                    evidence_level="P4", provenance=request.provenance,
                    issues=({"kind": "invalid_input", "message": "document and pointer are required"},),
                )
            try:
                value = json_pointer_get(request.inputs["document"],
                                         json_pointer_parts(request.inputs["pointer"]))
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                return ComputeResult(
                    request.id, self.manifest.id, request.capability, "error",
                    evidence_level="P4", provenance=request.provenance,
                    issues=({"kind": "pointer_failure", "message": str(exc)},),
                )
            return ComputeResult(request.id, self.manifest.id, request.capability, "ready",
                                 {"value": value}, evidence_level="P0",
                                 provenance=request.provenance)
        return ComputeResult(
            request.id, self.manifest.id, request.capability, "error",
            evidence_level="P4", provenance=request.provenance,
            issues=({"kind": "unknown_capability", "message": request.capability},),
        )


class StructuralDagProvider:
    manifest = ProviderManifest(
        id="atlas.structural.dag",
        version="1.0.0",
        family="structural",
        capabilities=("dag.execute",),
        input_schemas=("application/json",),
        output_schema="application/json",
        evidence_level="P0",
        deterministic=True,
        read_only=True,
        authority="provider",
        resources={"device": "cpu", "parallel": 1},
        description="Typed DAG validation and exact rational execution with receipts.",
    )

    def invoke(self, request: ComputeRequest) -> ComputeResult:
        if _backend(request) == "native":
            return _invoke_native(self.manifest, request)
        return _tag_backend(self._invoke_python(request), "python")

    def _invoke_python(self, request: ComputeRequest) -> ComputeResult:
        nodes = request.inputs.get("nodes")
        outputs = request.inputs.get("outputs")
        if not isinstance(nodes, list) or not isinstance(outputs, list):
            return ComputeResult(
                request.id, self.manifest.id, request.capability, "needs_input",
                evidence_level="P4", provenance=request.provenance,
                issues=({"kind": "invalid_input", "message": "nodes and outputs are required"},),
            )
        by_id: Dict[str, Mapping[str, Any]] = {}
        for node in nodes:
            if not isinstance(node, dict) or not isinstance(node.get("id"), str):
                return ComputeResult(
                    request.id, self.manifest.id, request.capability, "error",
                    evidence_level="P4", provenance=request.provenance,
                    issues=({"kind": "invalid_node", "message": "every node needs a string id"},),
                )
            if node["id"] in by_id:
                return ComputeResult(
                    request.id, self.manifest.id, request.capability, "error",
                    evidence_level="P4", provenance=request.provenance,
                    issues=({"kind": "duplicate_node", "message": node["id"]},),
                )
            by_id[node["id"]] = node
        for node in nodes:
            for arg in node.get("args", []):
                if arg not in by_id:
                    return ComputeResult(
                        request.id, self.manifest.id, request.capability, "error",
                        evidence_level="P4", provenance=request.provenance,
                        issues=({"kind": "unknown_input", "message": str(arg)},),
                    )
        for output in outputs:
            if output not in by_id:
                return ComputeResult(
                    request.id, self.manifest.id, request.capability, "error",
                    evidence_level="P4", provenance=request.provenance,
                    issues=({"kind": "unknown_output", "message": str(output)},),
                )

        state: Dict[str, int] = {}
        order: List[str] = []

        def visit(node_id: str) -> None:
            # 0/unvisited, 1/visiting, 2/done：未访问就是缺席，不是数值 0
            mark = state.get(node_id)
            if mark == 1:
                raise ValueError("cycle detected")
            if mark == 2:
                return
            state[node_id] = 1
            for arg in by_id[node_id].get("args", []):
                visit(arg)
            state[node_id] = 2
            order.append(node_id)

        try:
            for node in nodes:
                visit(node["id"])
        except ValueError as exc:
            return ComputeResult(
                request.id, self.manifest.id, request.capability, "error",
                evidence_level="P4", provenance=request.provenance,
                issues=({"kind": "invalid_dag", "message": str(exc)},),
            )

        values: Dict[str, Fraction] = {}
        receipts: List[Dict[str, Any]] = []
        for node_id in order:
            node = by_id[node_id]
            op = node.get("op")
            args = node.get("args", [])
            try:
                if op == "const":
                    value = _fraction(node.get("value"))
                elif op in ("add", "sub", "mul", "div"):
                    if len(args) != 2:
                        raise ValueError(f"{op} expects two arguments")
                    left = values[args[0]]
                    right = values[args[1]]
                    value = {"add": lambda: left + right,
                             "sub": lambda: left - right,
                             "mul": lambda: left * right,
                             "div": lambda: left / right}[op]()
                else:
                    raise ValueError(f"unknown structural operator {op!r}")
            except (ValueError, KeyError, ZeroDivisionError) as exc:
                return ComputeResult(
                    request.id, self.manifest.id, request.capability, "error",
                    evidence_level="P4", provenance=request.provenance,
                    issues=({"kind": "execution_failure", "message": str(exc),
                             "node": node_id},),
                )
            values[node_id] = value
            receipts.append({"node": node_id, "op": op, "value": _wire(value)})
        return ComputeResult(
            request.id, self.manifest.id, request.capability, "ready",
            {"values": {name: _wire(values[name]) for name in outputs}},
            evidence_level="P0",
            provenance={**request.provenance, "topological_order": order, "receipts": receipts},
        )


def builtin_providers() -> List[ComputeProvider]:
    from .oracle import ExactOracleProvider

    return [
        NonlinearIntervalProvider(),
        UnstructuredArtifactProvider(),
        StructuralDagProvider(),
        ExactOracleProvider(),
    ]
