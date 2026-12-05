"""Session-backed capability runs: seeds, schema binding and artifact pointers.

These tests exercise the one-capture path: a measurement session manifest feeds
capability discovery and execution without a second worker call.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
ATLAS = ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")


def measurement_session(artifact_status):
    summary = {"mean": 0.5, "norm": 2.0} if artifact_status == "observed" else {}
    return {
        "schema": "atlas.measurement_session/1",
        "id": "capability-session-e2e",
        "created_at": "2026-11-08T00:00:00Z",
        "model": {"model": "synth:dense", "adapter": "synthetic"},
        "spec": "synth:dense",
        "adapter": "synthetic",
        "input_ids": [1, 2, 3, 4],
        "input_digest": "sha256:inputs",
        "capture_digest": "sha256:capture",
        "device": "cpu",
        "dtype": "float32",
        "forwards": 1,
        "status": "ready" if artifact_status == "observed" else "partial",
        "artifacts": [{
            "id": "mlp0",
            "tap": "mlp0",
            "status": artifact_status,
            "dtype": "float32",
            "shape": [1, 4],
            "summary": summary,
            "meta": {
                "payload": {"mode": "summary"},
                "schemas": ["atlas.value.number/1"],
            },
        }],
        "meta": {},
    }


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_run_binds_measurement_session_inputs(tmp_path):
    env = os.environ.copy()
    env["ATLAS_ROOT"] = str(ROOT)
    plan_path = tmp_path / "plan.json"
    session_path = tmp_path / "session.json"
    run_path = tmp_path / "run.json"
    plan = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.value.json/1",
         "--to", "atlas.check_report/1",
         "--out", str(plan_path)],
        capture_output=True, text=True, env=env,
    )
    if plan.returncode != 0:
        pytest.fail("capability plan failed:\n%s\n%s" % (plan.stdout, plan.stderr))

    session_path.write_text(
        json.dumps(measurement_session("observed")), encoding="utf-8")
    annotated_path = tmp_path / "annotated-plan.json"
    annotated = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.value.json/1",
         "--to", "atlas.check_report/1",
         "--session", str(session_path),
         "--out", str(annotated_path)],
        capture_output=True, text=True, env=env,
    )
    if annotated.returncode != 0:
        pytest.fail("annotated plan failed:\n%s\n%s" % (
            annotated.stdout, annotated.stderr))
    annotated_plan = json.loads(annotated_path.read_text(encoding="utf-8"))
    assert annotated_plan["meta"]["session"]["satisfied"] == ["atlas.value.json/1"]
    assert annotated_plan["meta"]["session"]["ambiguous"] == []
    assert annotated_plan["meta"]["session"]["unsatisfied"] == []

    run = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(plan_path),
         "--session", str(session_path),
         "--out", str(run_path)],
        capture_output=True, text=True, env=env,
    )
    if run.returncode != 0:
        pytest.fail("session-backed run failed:\n%s\n%s" % (
            run.stdout, run.stderr))
    result = json.loads(run_path.read_text(encoding="utf-8"))
    assert result["complete"] is True
    assert result["source_session"] == "capability-session-e2e"
    assert result["steps"]["n1"]["status"] == "ready"
    assert result["steps"]["n1"]["output"]["schema"] == "atlas.check_report/1"

    empty_session = tmp_path / "missing-session.json"
    empty_session.write_text(
        json.dumps(measurement_session("missing")), encoding="utf-8")
    blocked = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(plan_path),
         "--session", str(empty_session),
         "--out", str(tmp_path / "blocked.json")],
        capture_output=True, text=True, env=env,
    )
    assert blocked.returncode != 0
    assert "缺少输入" in blocked.stderr

    inputs_path = tmp_path / "inputs.json"
    inputs_path.write_text(
        json.dumps({"atlas.value.json/1": {"probe": "explicit-wins"}}),
        encoding="utf-8",
    )
    explicit = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(plan_path),
         "--session", str(empty_session),
         "--inputs", str(inputs_path),
         "--out", str(tmp_path / "explicit.json")],
        capture_output=True, text=True, env=env,
    )
    if explicit.returncode != 0:
        pytest.fail("explicit inputs did not override session:\n%s\n%s" % (
            explicit.stdout, explicit.stderr))
    explicit_result = json.loads(
        (tmp_path / "explicit.json").read_text(encoding="utf-8"))
    assert explicit_result["complete"] is True
    assert "source_session" not in explicit_result


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_plan_session_partial_annotation(tmp_path):
    env = os.environ.copy()
    env["ATLAS_ROOT"] = str(ROOT)
    session_path = tmp_path / "session.json"
    session_path.write_text(
        json.dumps(measurement_session("observed")), encoding="utf-8")
    annotated_path = tmp_path / "annotated-ledger-plan.json"
    annotated = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.role_build_request/1,atlas.query_candidates/1,atlas.value.number/1",
         "--to", "atlas.query_plan/1",
         "--session", str(session_path),
         "--out", str(annotated_path)],
        capture_output=True, text=True, env=env,
    )
    if annotated.returncode != 0:
        pytest.fail("annotated ledger plan failed:\n%s\n%s" % (
            annotated.stdout, annotated.stderr))
    annotated_plan = json.loads(annotated_path.read_text(encoding="utf-8"))
    assert annotated_plan["meta"]["session"]["satisfied"] == []
    assert annotated_plan["meta"]["session"]["ambiguous"] == [
        "atlas.value.number/1"
    ]
    assert annotated_plan["meta"]["session"]["unsatisfied"] == [
        "atlas.query_candidates/1", "atlas.role_build_request/1"
    ]


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_session_seeds_discovery_and_run(tmp_path):
    env = os.environ.copy()
    env["ATLAS_ROOT"] = str(ROOT)
    session_path = tmp_path / "session.json"
    report_path = tmp_path / "discovery.json"
    run_path = tmp_path / "run.json"
    session_path.write_text(
        json.dumps(measurement_session("observed")), encoding="utf-8")
    discovery = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--session", str(session_path),
         "--depth", "2",
         "--limit", "50",
         "--out", str(report_path)],
        capture_output=True, text=True, env=env,
    )
    if discovery.returncode != 0:
        pytest.fail("session-seeded discovery failed:\n%s\n%s" % (
            discovery.stdout, discovery.stderr))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["meta"]["source_session"] == "capability-session-e2e"
    assert "atlas.value.json/1" in report["meta"]["session_schemas"]
    targets = {item["schema"]: item for item in report["targets"]}
    assert "atlas.check_report/1" in targets
    plan = targets["atlas.check_report/1"]["plan"]
    assert [item["name"] for item in plan["inputs"]] == ["atlas.value.json/1"]
    assert plan["meta"]["session"]["satisfied"] == ["atlas.value.json/1"]
    assert plan["meta"]["session"]["ambiguous"] == []

    run = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--discovery", str(report_path),
         "--target", "atlas.check_report/1",
         "--session", str(session_path),
         "--out", str(run_path)],
        capture_output=True, text=True, env=env,
    )
    if run.returncode != 0:
        pytest.fail("session-seeded run failed:\n%s\n%s" % (
            run.stdout, run.stderr))
    result = json.loads(run_path.read_text(encoding="utf-8"))
    assert result["complete"] is True
    assert result["source_session"] == "capability-session-e2e"
    assert result["root_schemas"] == {"n1": "atlas.check_report/1"}

    empty_session = tmp_path / "empty-session.json"
    empty_session.write_text(
        json.dumps(measurement_session("missing")), encoding="utf-8")
    blocked = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--session", str(empty_session),
         "--out", str(tmp_path / "blocked-discovery.json")],
        capture_output=True, text=True, env=env,
    )
    assert blocked.returncode != 0
    assert "没有 observed artifact" in blocked.stderr


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_run_explicit_artifact_bindings(tmp_path):
    env = os.environ.copy()
    env["ATLAS_ROOT"] = str(ROOT)
    plan_path = tmp_path / "plan.json"
    session_path = tmp_path / "session.json"
    bindings_path = tmp_path / "bindings.json"
    run_path = tmp_path / "run.json"
    plan = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.value.json/1",
         "--to", "atlas.check_report/1",
         "--out", str(plan_path)],
        capture_output=True, text=True, env=env,
    )
    if plan.returncode != 0:
        pytest.fail("capability plan failed:\n%s\n%s" % (plan.stdout, plan.stderr))
    session_path.write_text(
        json.dumps(measurement_session("observed")), encoding="utf-8")
    bindings = {"atlas.value.json/1": "artifact:mlp0#/summary"}
    bindings_path.write_text(json.dumps(bindings), encoding="utf-8")

    run = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(plan_path),
         "--session", str(session_path),
         "--bindings", str(bindings_path),
         "--out", str(run_path)],
        capture_output=True, text=True, env=env,
    )
    if run.returncode != 0:
        pytest.fail("binding run failed:\n%s\n%s" % (run.stdout, run.stderr))
    result = json.loads(run_path.read_text(encoding="utf-8"))
    assert result["complete"] is True
    assert result["source_session"] == "capability-session-e2e"
    assert result["input_sources"] == {
        "atlas.value.json/1": "binding:artifact:mlp0#/summary"
    }

    bad_bindings = tmp_path / "bad-bindings.json"
    bad_bindings.write_text(
        json.dumps({"atlas.value.json/1": "artifact:mlp0#/nope"}),
        encoding="utf-8",
    )
    missing = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(plan_path),
         "--session", str(session_path),
         "--bindings", str(bad_bindings),
         "--out", str(tmp_path / "missing.json")],
        capture_output=True, text=True, env=env,
    )
    assert missing.returncode != 0
    assert "pointer" in missing.stderr

    no_session = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(plan_path),
         "--bindings", str(bindings_path),
         "--out", str(tmp_path / "no-session.json")],
        capture_output=True, text=True, env=env,
    )
    assert no_session.returncode != 0
    assert "需要 --session" in no_session.stderr

    inputs_path = tmp_path / "inputs.json"
    inputs_path.write_text(
        json.dumps({"atlas.value.json/1": {"probe": "explicit"}}),
        encoding="utf-8",
    )
    conflict = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(plan_path),
         "--session", str(session_path),
         "--bindings", str(bindings_path),
         "--inputs", str(inputs_path),
         "--out", str(tmp_path / "conflict.json")],
        capture_output=True, text=True, env=env,
    )
    assert conflict.returncode != 0
    assert "不能同时" in conflict.stderr
