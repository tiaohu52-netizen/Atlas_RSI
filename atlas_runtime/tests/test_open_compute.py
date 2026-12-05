"""Contracts and regression tests for open computation providers."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

from atlas_runtime.compute_providers import (
    ComputeRequest,
    ComputeResult,
    ProviderManifest,
    ProviderRegistry,
)
from atlas_runtime.compute_providers.builtin import (
    StructuralDagProvider,
    UnstructuredArtifactProvider,
)


def manifest(provider_id: str, capability: str = "demo.run", version: str = "1.0.0"):
    return ProviderManifest(
        id=provider_id,
        version=version,
        family="structural",
        capabilities=(capability,),
        input_schemas=("application/json",),
        output_schema="application/json",
        evidence_level="P0",
        deterministic=True,
        read_only=True,
        authority="provider",
    )


class DemoProvider:
    def __init__(self, provider_id: str, capability: str = "demo.run", version: str = "1.0.0"):
        self.manifest = manifest(provider_id, capability, version)

    def invoke(self, request: ComputeRequest) -> ComputeResult:
        return ComputeResult(request.id, self.manifest.id, request.capability, "ready", {"ok": True})


def test_inventory_and_resolution_are_unique_and_version_compatible():
    registry = ProviderRegistry([DemoProvider("demo.one")])
    assert registry.inventory()[0]["id"] == "demo.one"
    assert registry.resolve("demo.run").status == "resolved"
    assert registry.resolve("demo.run", version="1.1").status == "missing"
    newer = ProviderRegistry([DemoProvider("demo.newer", version="1.1.0")])
    assert newer.resolve("demo.run", version="1.0").status == "resolved"
    assert registry.resolve("demo.run", version="2.0").status == "missing"
    assert registry.resolve("demo.run", family="nonlinear").status == "missing"


def test_ambiguous_provider_resolution_fails_closed():
    registry = ProviderRegistry([DemoProvider("demo.one"), DemoProvider("demo.two")])
    resolution = registry.resolve("demo.run")
    assert resolution.status == "ambiguous"
    assert set(resolution.candidates) == {"demo.one", "demo.two"}
    result = registry.invoke(ComputeRequest("r1", "demo.run"))
    assert result.status == "needs_backend"
    assert result.value is None
    assert result.issues[0]["kind"] == "ambiguous"


def test_duplicate_provider_ids_are_rejected():
    registry = ProviderRegistry([DemoProvider("demo.same"), DemoProvider("demo.same")])
    with pytest.raises(ValueError, match="duplicate compute provider id"):
        registry.inventory()


def test_result_contract_forbids_success_without_value_and_failure_with_value():
    with pytest.raises(ValueError, match="ready results require a value"):
        ComputeResult("r1", "demo.one", "demo.run", "ready")
    with pytest.raises(ValueError, match="non-ready results must not carry a value"):
        ComputeResult("r1", "demo.one", "demo.run", "needs_backend", {"partial": True})


def test_unstructured_profile_and_json_pointer_are_deterministic_p0():
    provider = UnstructuredArtifactProvider()
    profile = provider.invoke(ComputeRequest("r1", "artifact.profile", {"content": "a\nb"}))
    assert profile.status == "ready"
    assert profile.evidence_level == "P0"
    assert profile.value["bytes"] == 3
    assert profile.value["lines"] == 2
    assert len(profile.value["sha256"]) == 64
    debug_profile = provider.invoke(
        ComputeRequest("r1", "artifact.profile", {"content": "a\nb"}, params={"backend": "python"})
    )
    assert debug_profile.value == profile.value
    extracted = provider.invoke(
        ComputeRequest("r2", "json.pointer", {"document": {"a/b": {"~x": [7]}}, "pointer": "/a~1b/~0x/0"})
    )
    assert extracted.status == "ready"
    assert extracted.value == {"value": 7}
    debug_extracted = provider.invoke(
        ComputeRequest(
            "r2", "json.pointer",
            {"document": {"a/b": {"~x": [7]}}, "pointer": "/a~1b/~0x/0"},
            params={"backend": "python"},
        )
    )
    assert debug_extracted.value == extracted.value


def test_structural_dag_validates_and_executes_exact_rationals():
    provider = StructuralDagProvider()
    request = ComputeRequest(
        "r1",
        "dag.execute",
        {
            "nodes": [
                {"id": "x", "op": "const", "value": "1/3"},
                {"id": "y", "op": "const", "value": "2/3"},
                {"id": "sum", "op": "add", "args": ["x", "y"]},
                {"id": "twice", "op": "mul", "args": ["sum", "y"]},
            ],
            "outputs": ["twice"],
        },
    )
    result = provider.invoke(request)
    assert result.status == "ready"
    assert result.value == {"values": {"twice": "2/3"}}
    assert result.provenance["topological_order"] == ["x", "y", "sum", "twice"]
    assert len(result.provenance["receipts"]) == 4
    debug = provider.invoke(
        ComputeRequest("r1", "dag.execute", request.inputs, params={"backend": "python"})
    )
    assert debug.value == result.value
    assert debug.provenance["topological_order"] == result.provenance["topological_order"]
    assert debug.provenance["receipts"] == result.provenance["receipts"]


@pytest.mark.parametrize(
    "nodes,outputs,kind",
    [
        ([{"id": "a", "op": "add", "args": ["a"]}], ["a"], "invalid_dag"),
        ([{"id": "a", "op": "const", "value": 1}, {"id": "a", "op": "const", "value": 2}], ["a"], "duplicate_node"),
        ([{"id": "a", "op": "const", "value": 1}], ["missing"], "unknown_output"),
        ([{"id": "a", "op": "const", "value": 1}, {"id": "b", "op": "add", "args": ["a", "missing"]}], ["b"], "unknown_input"),
    ],
)
def test_structural_dag_rejects_invalid_graphs(nodes, outputs, kind):
    result = StructuralDagProvider().invoke(ComputeRequest("r1", "dag.execute", {"nodes": nodes, "outputs": outputs}))
    assert result.status == "error"
    assert result.value is None
    assert result.issues[0]["kind"] == kind


def test_nonlinear_interval_provider_evaluates_or_reports_missing_backend():
    pytest.importorskip("mpmath")
    from atlas_runtime.compute_providers.builtin import NonlinearIntervalProvider

    provider = NonlinearIntervalProvider()
    result = provider.invoke(
        ComputeRequest(
            "r1",
            "interval.evaluate",
            {
                "expression": {"mul": [{"symbol": "x"}, {"symbol": "x"}]},
                "intervals": {"x": [1, 2]},
            },
        )
    )
    assert result.status == "ready"
    assert result.evidence_level == "P1"
    assert float(result.value["lower"]) == pytest.approx(1.0)
    assert float(result.value["upper"]) == pytest.approx(4.0)
    debug = provider.invoke(
        ComputeRequest(
            "r1", "interval.evaluate",
            {
                "expression": {"mul": [{"symbol": "x"}, {"symbol": "x"}]},
                "intervals": {"x": [1, 2]},
            },
            params={"backend": "python"},
        )
    )
    assert debug.status == "ready"
    assert float(result.value["lower"]) <= float(debug.value["lower"])
    assert float(result.value["upper"]) >= float(debug.value["upper"])
    assert float(result.value["width"]) >= 0


def test_missing_native_backend_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setenv("ATLAS_BIN", str(tmp_path / "missing-atlas"))
    result = UnstructuredArtifactProvider().invoke(
        ComputeRequest("r1", "artifact.profile", {"content": "abc"})
    )
    assert result.status == "needs_backend"
    assert result.value is None
    assert result.evidence_level == "P4"
    assert result.issues[0]["kind"] == "missing_native_backend"


def test_worker_open_compute_is_planner_eligible_and_invokes_builtin():
    from atlas_runtime.derivation_program import catalog_operations
    from python.worker_op_open_compute import REPORT_SCHEMA, op_open_compute
    from worker_protocol import mode_index, operation_index, worker_ops

    assert "open_compute" in set(worker_ops())
    rows = operation_index(discovery=True)
    catalog = catalog_operations([], set(), [*rows, *mode_index(rows)])
    assert "worker:open_compute" in catalog
    assert "worker_mode:open_compute/invoke" in catalog

    output = op_open_compute(
        None,
        {
            "action": "invoke",
            "output_contract": REPORT_SCHEMA,
            "request": {
                "id": "r1",
                "capability": "artifact.profile",
                "inputs": {"content": "abc"},
                "provenance": {"test": True},
            },
        },
    )[0]["done"]["output"]["value"]
    assert output["status"] == "ready"
    assert output["result"]["value"]["bytes"] == 3
    assert output["precision"] == "P0"
