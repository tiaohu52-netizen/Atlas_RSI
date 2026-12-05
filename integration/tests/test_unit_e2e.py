"""End-to-end: real capture signals -> unit.evaluate -> candidates -> obligations -> session.

The chain deliberately crosses the language boundary:
- Python capture executes a real torch forward and produces measured summaries;
- `atlas_runtime.unit_signals` carries the declared identity;
- the one `atlas` CLI routes the pure component operations;
- `atlas check` validates every artifact.
"""
from __future__ import annotations
import os

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import torch  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest("torch 未安装；unit e2e 用例跳过") from exc

from atlas_runtime import api
from atlas_runtime.unit_signals import build_evaluate_request, signal_from_capture

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")
MODEL = "synth:dense"
INPUT_IDS = [1, 2, 3]
UNIT_ID = "u.o_proj.0"
SUBJECT = "candidate:e2e"


def declaration(phase: str, zero: bool) -> dict:
    doc = {
        "schema": "atlas.capture.taps/1",
        "taps": [
            {
                "id": "o0",
                "tensor": "activation:model.layers.0.self_attn.o_proj",
                "selectors": [
                    {"axis": "dim", "index": {"range": {"start": 0, "end": 7}}}
                ],
                "when": {"event": "forward", "phase": phase},
                "payload": {"mode": "summary", "max_bytes": 0},
                "summary": ["mean"],
                "meta": {},
            }
        ],
    }
    if zero:
        doc["interventions"] = [
            {"id": "z0", "kind": "zero", "target": "o0", "order": 0, "meta": {}}
        ]
    return doc


def capture(phase: str, zero: bool) -> dict:
    doc = api.capture(MODEL, declaration(phase, zero), INPUT_IDS, device="cpu")
    result = doc["results"][0]
    assert result["status"] == "observed", result
    return result


def invoke(operation: str, bindings: dict[str, tuple[str, object]]) -> dict:
    payload = {
        "operation": operation,
        "inputs": {
            name: {
                "kind": "inline",
                "value": {"schema": schema, "value": value},
            }
            for name, (schema, value) in bindings.items()
        },
    }
    with tempfile.NamedTemporaryFile(
        "w", suffix=".json", delete=False, encoding="utf-8"
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False)
        path = handle.name
    try:
        run = subprocess.run(
            [str(BIN), "component", "invoke", path],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    finally:
        Path(path).unlink()
    assert run.returncode == 0, f"{run.stderr}\n{run.stdout}"
    return json.loads(run.stdout)["output"]["value"]


def check(path: Path) -> dict:
    run = subprocess.run(
        [str(BIN), "check", str(path), "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert run.returncode == 0, f"{run.stderr}\n{run.stdout}"
    report = json.loads(run.stdout)
    assert report["ok"], report
    return report


class UnitEndToEnd(unittest.TestCase):
    def test_capture_to_unit_to_candidates_to_obligations_and_session(self):
        baseline = capture("before", zero=False)
        after = capture("after_intervention", zero=True)
        unit = {
            "schema": "atlas.unit/1",
            "id": UNIT_ID,
            "kind": "function",
            "label": "layer 0 o_proj slice",
            "region": ["o0"],
            "input_domain": "synth:dense:[1,2,3]",
            "observation_quantity": "activation.mean",
            "observation_unit": "dimensionless",
            "boundary": {
                "in_ports": [],
                "out_ports": [],
                "upstream_units": [],
                "downstream_units": [],
                "bypasses": [],
                "bypass_undeclared": False,
            },
            "meta": {"captured_from": "model.layers.0.self_attn.o_proj"},
        }
        signals = {"o0": signal_from_capture(after, "dimensionless")}
        baseline_signals = {"o0": signal_from_capture(baseline, "dimensionless")}
        request = build_evaluate_request(unit, signals, baseline_signals)

        result = invoke(
            "process.unit_evaluate",
            {"request": ("atlas.unit_evaluate_request/1", request)},
        )
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["unit_id"], UNIT_ID)
        self.assertEqual(result["identity"]["estimator"], "mean")
        self.assertEqual(result["region"], ["o0"])
        self.assertAlmostEqual(
            result["response"]["reference"], baseline["summary"]["mean"], places=6
        )
        self.assertAlmostEqual(
            result["response"]["value"],
            -float(baseline["summary"]["mean"]),
            places=6,
        )

        tmp = Path(tempfile.mkdtemp(prefix="atlas-unit-e2e-"))
        result_path = tmp / "unit_result.json"
        result_path.write_text(json.dumps(result), encoding="utf-8")
        check(result_path)

        candidates = invoke(
            "process.function_candidates",
            {
                "request": (
                    "atlas.function_candidates_request/1",
                    {
                        "schema": "atlas.function_candidates_request/1",
                        "unit_results": [result],
                        "intervention_evidence": [],
                        "grouping": {"by": "input_domain", "min_units": 1},
                    },
                )
            },
        )
        self.assertEqual(candidates["status"], "ok", candidates)
        self.assertEqual(len(candidates["candidates"]), 1)
        candidate_id = candidates["candidates"][0]["id"]

        ledger = {
            "schema": "atlas.obligation_ledger/1",
            "obligations": [
                {
                    "schema": "atlas.explanation_obligation/1",
                    "id": "o_open",
                    "subject_id": candidate_id,
                    "proposition_kind": "response_relation",
                    "owner": "e2e",
                    "candidate_digest": "sha256:e2e",
                    "required_evidence": {
                        "observation_kinds": ["activation.mean"],
                        "comparison_relations": [],
                        "counterfactual_required": False,
                        "negative_cases_required": False,
                        "independent_verifier_required": False,
                    },
                    "evidence_bindings": {},
                    "status": "open",
                    "unresolved": ["independent replication"],
                },
                {
                    "schema": "atlas.explanation_obligation/1",
                    "id": "o_closed",
                    "subject_id": candidate_id,
                    "proposition_kind": "response_relation",
                    "owner": "e2e",
                    "candidate_digest": "sha256:e2e",
                    "required_evidence": {
                        "observation_kinds": ["activation.mean"],
                        "comparison_relations": [],
                        "counterfactual_required": False,
                        "negative_cases_required": False,
                        "independent_verifier_required": False,
                    },
                    "evidence_bindings": {"activation.mean": [str(result_path)]},
                    "status": "locally_closed",
                    "unresolved": [],
                    "unavailable_authority": [],
                },
            ],
        }
        ledger_path = tmp / "ledger.json"
        ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
        check(ledger_path)

        status = invoke(
            "process.obligation_status",
            {
                "ledger": ("atlas.obligation_ledger/1", ledger),
                "subject_id": ("atlas.value.string/1", candidate_id),
            },
        )
        self.assertEqual(status["status"], "ok", status)
        by_id = {item["id"]: item for item in status["obligations"]}
        self.assertEqual(by_id["o_open"]["effective_status"], "open")
        self.assertEqual(by_id["o_closed"]["effective_status"], "locally_closed")
        self.assertEqual(len(status["gaps"]), 1)
        self.assertEqual(status["gaps"][0]["obligation_id"], "o_open")

        graph = invoke(
            "process.obligation_dependency_graph",
            {"ledger": ("atlas.obligation_ledger/1", ledger)},
        )
        self.assertEqual(graph["status"], "ok", graph)
        self.assertEqual(len(graph["graph"]["nodes"]), 2)

        session_path = tmp / "session.json"
        run = subprocess.run(
            [
                str(BIN),
                "session",
                "open",
                "--id",
                "s.unit.e2e",
                "--created-at",
                "2026-10-30T00:00:00Z",
                "--bindings",
                f"model={MODEL}",
                "--out",
                str(session_path),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        appended_path = tmp / "session_appended.json"
        run = subprocess.run(
            [
                str(BIN),
                "session",
                "append",
                str(session_path),
                "--question",
                "layer 0 o_proj response under zero intervention",
                "--operation",
                "process.unit_evaluate",
                "--status",
                "ok",
                "--result-ref",
                str(result_path),
                "--evidence",
                str(result_path),
                "--out",
                str(appended_path),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        check(appended_path)

        graph_path = tmp / "capability.json"
        run = subprocess.run(
            [str(BIN), "capability", "graph", "--out", str(graph_path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        capability = json.loads(graph_path.read_text(encoding="utf-8"))
        operation_nodes = {
            node["id"]
            for node in capability["nodes"]
            if node["kind"] == "operation"
        }
        for operation in (
            "process.unit_evaluate",
            "process.function_candidates",
            "process.obligation_status",
        ):
            self.assertIn(f"operation:{operation}", operation_nodes)
