"""Real CPU probe: capture -> unit.evaluate -> candidates -> obligations -> session.

This is an experiment artifact generator, not a second CLI. It uses the Python
capture backend only as the upstream recorder; every semantic decision is made
by `atlas component invoke` and validated with `atlas check`.
"""
from __future__ import annotations
from atlas_runtime.tool_args import parse

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas_runtime.py_discipline import tool_schema_id

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("ATLAS_BIN", ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")))
MODEL = "synth:dense"
INPUT_IDS = [1, 2, 3]


def declaration(phase: str, zero: bool) -> dict:
    doc = {
        "schema": tool_schema_id("capture.taps"),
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


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def invoke(operation: str, bindings: dict, out: Path) -> dict:
    payload = {
        "operation": operation,
        "inputs": {
            name: {"kind": "inline", "value": {"schema": schema, "value": value}}
            for name, (schema, value) in bindings.items()
        },
    }
    request_path = out / "invoke_request.json"
    write(request_path, payload)
    run = subprocess.run(
        [str(BIN), "component", "invoke", str(request_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    request_path.unlink()
    if run.returncode != 0:
        raise SystemExit(f"invoke failed: {operation}\n{run.stderr}\n{run.stdout}")
    return json.loads(run.stdout)["output"]["value"]


def check(path: Path) -> None:
    run = subprocess.run(
        [str(BIN), "check", str(path), "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if run.returncode != 0 or not json.loads(run.stdout).get("ok"):
        raise SystemExit(f"atlas check failed: {path}\n{run.stdout}\n{run.stderr}")


def main(argv=None) -> int:
    args = parse("unit_e2e_probe", argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from atlas_runtime import api
    from atlas_runtime.unit_signals import build_evaluate_request, signal_from_capture

    baseline = api.capture(MODEL, declaration("before", False), INPUT_IDS, device=args.device)["results"][0]
    after = api.capture(
        MODEL, declaration("after_intervention", True), INPUT_IDS, device=args.device
    )["results"][0]
    write(out / "capture_baseline.json", baseline)
    write(out / "capture_after.json", after)
    for result in (baseline, after):
        if result.get("status") != "observed":
            raise SystemExit(f"capture was not observed: {result}")

    unit = {
        "schema": tool_schema_id("unit"),
        "id": "unit.%s.%d" % (args.role.replace("/", "_"), args.layer),
        "kind": "function",
        "label": "%s[%d]" % (args.role, args.layer),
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
    request = build_evaluate_request(
        unit,
        {"o0": signal_from_capture(after, "dimensionless")},
        {"o0": signal_from_capture(baseline, "dimensionless")},
    )
    write(out / "unit_evaluate_request.json", request)
    unit_result = invoke(
        "process.unit_evaluate",
        {"request": (tool_schema_id("unit_evaluate_request"), request)},
        out,
    )
    write(out / "unit_result.json", unit_result)
    check(out / "unit_result.json")

    candidates_request = {
        "schema": tool_schema_id("function_candidates_request"),
        "unit_results": [unit_result],
        "intervention_evidence": [],
        "grouping": {"by": "input_domain", "min_units": 1},
    }
    write(out / "function_candidates_request.json", candidates_request)
    candidates = invoke(
        "process.function_candidates",
        {"request": (tool_schema_id("function_candidates_request"), candidates_request)},
        out,
    )
    write(out / "function_candidates_result.json", candidates)
    check(out / "function_candidates_result.json")
    candidate_id = candidates["candidates"][0]["id"]

    ledger = {
        "schema": tool_schema_id("obligation_ledger"),
        "obligations": [
            {
                "schema": tool_schema_id("explanation_obligation"),
                "id": "o_open",
                "subject_id": candidate_id,
                "proposition_kind": "response_relation",
                "owner": "scripts/verify/unit_e2e_probe.py",
                "candidate_digest": "sha256:fixture",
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
                "schema": tool_schema_id("explanation_obligation"),
                "id": "o_closed",
                "subject_id": candidate_id,
                "proposition_kind": "response_relation",
                "owner": "scripts/verify/unit_e2e_probe.py",
                "candidate_digest": "sha256:fixture",
                "required_evidence": {
                    "observation_kinds": ["activation.mean"],
                    "comparison_relations": [],
                    "counterfactual_required": False,
                    "negative_cases_required": False,
                    "independent_verifier_required": False,
                },
                "evidence_bindings": {
                    "activation.mean": [str(out / "unit_result.json")]
                },
                "status": "locally_closed",
                "unresolved": [],
                "unavailable_authority": [],
            },
        ],
    }
    write(out / "obligation_ledger.json", ledger)
    check(out / "obligation_ledger.json")
    status = invoke(
        "process.obligation_status",
        {
            "ledger": (tool_schema_id("obligation_ledger"), ledger),
            "subject_id": (tool_schema_id("value.string"), candidate_id),
        },
        out,
    )
    write(out / "obligation_status.json", status)
    check(out / "obligation_status.json")
    gaps = invoke(
        "process.obligation_gaps",
        {"ledger": (tool_schema_id("obligation_ledger"), ledger)},
        out,
    )
    write(out / "obligation_gaps.json", gaps)
    check(out / "obligation_gaps.json")
    graph = invoke(
        "process.obligation_dependency_graph",
        {"ledger": (tool_schema_id("obligation_ledger"), ledger)},
        out,
    )
    write(out / "obligation_graph.json", graph)
    check(out / "obligation_graph.json")

    session_path = out / "session.json"
    subprocess.run(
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
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    appended = out / "session_appended.json"
    subprocess.run(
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
            str(out / "unit_result.json"),
            "--evidence",
            str(out / "unit_result.json"),
            "--out",
            str(appended),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    check(appended)

    summary = {
        "model": MODEL,
        "device": args.device,
        "baseline_mean": baseline["summary"]["mean"],
        "after_mean": after["summary"]["mean"],
        "unit_status": unit_result["status"],
        "unit_response": unit_result["response"],
        "candidate_ids": [item["id"] for item in candidates["candidates"]],
        "obligation_status": [
            {"id": item["id"], "effective": item["effective_status"]}
            for item in status["obligations"]
        ],
        "gaps": [item["obligation_id"] for item in gaps["gaps"]],
        "graph_nodes": len(graph["graph"]["nodes"]),
        "session": str(appended),
    }
    write(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
