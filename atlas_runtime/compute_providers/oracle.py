"""Native exact oracle provider with an editable Python debug backend."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
from typing import Any, Mapping

from .builtin import _backend, _invoke_native
from .contract import ComputeProvider, ComputeRequest, ComputeResult, ProviderManifest


def _inline_inputs(request: ComputeRequest) -> dict[str, Any]:
    inputs = dict(request.inputs)
    source = inputs.get("source")
    if isinstance(source, (str, Path)):
        inputs["source"] = json.loads(Path(source).read_text(encoding="utf-8"))
    return inputs


def _debug_result(request: ComputeRequest, report: Mapping[str, Any]) -> ComputeResult:
    status = str(report.get("status") or "")
    provenance = {**request.provenance, "backend": "python", "kernel": "exact-sparse-polynomial"}
    if status == "ready":
        return ComputeResult(
            request.id, "atlas.structural.oracle", request.capability, "ready",
            dict(report), evidence_level="P0", provenance=provenance,
        )
    if status == "budget_exceeded":
        return ComputeResult(
            request.id, "atlas.structural.oracle", request.capability, "undetermined",
            evidence_level="P4", provenance=provenance,
            issues=({"kind": "budget_exceeded", "message": "oracle study budget exceeded", "report": dict(report)},),
        )
    return ComputeResult(
        request.id, "atlas.structural.oracle", request.capability, "needs_input",
        evidence_level="P4", provenance=provenance,
        issues=({"kind": "invalid_input", "message": str(report.get("error") or "invalid oracle study"), "report": dict(report)},),
    )


class ExactOracleProvider:
    manifest = ProviderManifest(
        id="atlas.structural.oracle",
        version="1.0.0",
        family="structural",
        capabilities=("oracle.study",),
        input_schemas=("application/json",),
        output_schema="application/json",
        evidence_level="P0",
        deterministic=True,
        read_only=True,
        authority="provider",
        resources={"device": "cpu", "parallel": 1},
        description="Exact sparse-polynomial minimal measurement languages and counterexamples.",
    )

    def invoke(self, request: ComputeRequest) -> ComputeResult:
        if _backend(request) == "native":
            if isinstance(request.inputs.get("source"), (str, Path)):
                request = replace(request, inputs=_inline_inputs(request))
            return _invoke_native(self.manifest, request)
        from atlas_runtime.specimens.oracle import study

        inputs = _inline_inputs(request)
        report = study(
            inputs["source"], inputs["operators"], inputs["steps"],
            targets=inputs.get("targets"), plan=inputs.get("plan"),
            witness=inputs.get("witness", True), **dict(request.params.get("limits") or {}),
        )
        return _debug_result(request, report)
