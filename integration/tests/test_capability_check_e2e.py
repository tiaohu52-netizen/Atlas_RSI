"""Registered check laws: capability plans, discoveries, shared plans and results.

Valid artifacts must pass the registered structural contract plus the semantic
lint rules; tampered roots, targets or complete flags must fail.
"""
from __future__ import annotations
import os

import json
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
ATLAS = ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_artifacts_pass_registered_check_rules(tmp_path):
    plan_path = tmp_path / "plan.json"
    plan = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.value.json/1",
         "--to", "atlas.check_report/1",
         "--out", str(plan_path)],
        capture_output=True, text=True,
    )
    if plan.returncode != 0:
        pytest.fail("capability plan failed:\n%s\n%s" % (plan.stdout, plan.stderr))
    checked = subprocess.run(
        [str(ATLAS), "check", str(plan_path)],
        capture_output=True, text=True,
    )
    if checked.returncode != 0:
        pytest.fail("plan check failed:\n%s\n%s" % (checked.stdout, checked.stderr))
    assert "capability_plan.plan_law" in checked.stdout

    inputs_path = tmp_path / "check-inputs.json"
    inputs_path.write_text(
        json.dumps({"atlas.value.json/1": {"probe": "registered-result"}}),
        encoding="utf-8",
    )
    run_path = tmp_path / "check-run.json"
    run = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(plan_path),
         "--inputs", str(inputs_path),
         "--out", str(run_path)],
        capture_output=True, text=True,
    )
    if run.returncode != 0:
        pytest.fail("capability run failed:\n%s\n%s" % (run.stdout, run.stderr))
    checked_run = subprocess.run(
        [str(ATLAS), "check", str(run_path)],
        capture_output=True, text=True,
    )
    if checked_run.returncode != 0:
        pytest.fail("run check failed:\n%s\n%s" % (
            checked_run.stdout, checked_run.stderr))
    assert "contract:shared_plan_result" in checked_run.stdout
    assert "shared_plan_result.complete" in checked_run.stdout

    run_artifact = json.loads(run_path.read_text(encoding="utf-8"))
    run_artifact["complete"] = False
    bad_run_path = tmp_path / "bad-run.json"
    bad_run_path.write_text(json.dumps(run_artifact), encoding="utf-8")
    bad_run = subprocess.run(
        [str(ATLAS), "check", str(bad_run_path)],
        capture_output=True, text=True,
    )
    assert bad_run.returncode != 0
    assert "shared_plan_result.complete" in bad_run.stdout

    shared_plan = {
        "schema": "atlas.shared_plan/1",
        "id": "law-check",
        "globals": {
            "a": {"schema": "atlas.value.json/1", "value": {"probe": "law"}}
        },
        "nodes": [{
            "id": "n1",
            "operation": "check.artifact",
            "effect": "read",
            "inputs": {"artifact": "global:a"},
            "output_schema": "atlas.check_report/1",
        }],
        "roots": ["n1"],
    }
    shared_path = tmp_path / "shared-plan.json"
    shared_path.write_text(json.dumps(shared_plan), encoding="utf-8")
    checked_shared = subprocess.run(
        [str(ATLAS), "check", str(shared_path)],
        capture_output=True, text=True,
    )
    if checked_shared.returncode != 0:
        pytest.fail("shared plan check failed:\n%s\n%s" % (
            checked_shared.stdout, checked_shared.stderr))
    assert "shared_plan.structure" in checked_shared.stdout

    shared_plan["roots"] = ["missing"]
    broken_shared_path = tmp_path / "broken-shared-plan.json"
    broken_shared_path.write_text(json.dumps(shared_plan), encoding="utf-8")
    broken_shared = subprocess.run(
        [str(ATLAS), "check", str(broken_shared_path)],
        capture_output=True, text=True,
    )
    assert broken_shared.returncode != 0
    assert "shared_plan.structure" in broken_shared.stdout

    generated = json.loads(plan_path.read_text(encoding="utf-8"))
    generated["roots"] = ["cell:missing"]
    broken_path = tmp_path / "broken-plan.json"
    broken_path.write_text(json.dumps(generated), encoding="utf-8")
    broken = subprocess.run(
        [str(ATLAS), "check", str(broken_path)],
        capture_output=True, text=True,
    )
    assert broken.returncode != 0
    assert "capability_plan.plan_law" in broken.stdout

    generated = json.loads(plan_path.read_text(encoding="utf-8"))
    generated["target_schema"] = "atlas.value.number/1"
    mismatch_path = tmp_path / "target-mismatch-plan.json"
    mismatch_path.write_text(json.dumps(generated), encoding="utf-8")
    mismatch = subprocess.run(
        [str(ATLAS), "check", str(mismatch_path)],
        capture_output=True, text=True,
    )
    assert mismatch.returncode != 0
    assert "no root produces target_schema" in mismatch.stdout

    discovery_path = tmp_path / "discovery.json"
    discovery = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--from", "atlas.capability_request/1",
         "--depth", "3",
         "--limit", "50",
         "--out", str(discovery_path)],
        capture_output=True, text=True,
    )
    if discovery.returncode != 0:
        pytest.fail("capability discover failed:\n%s\n%s" % (
            discovery.stdout, discovery.stderr))
    checked = subprocess.run(
        [str(ATLAS), "check", str(discovery_path)],
        capture_output=True, text=True,
    )
    if checked.returncode != 0:
        pytest.fail("discovery check failed:\n%s\n%s" % (
            checked.stdout, checked.stderr))
    assert "capability_discovery.plan_law" in checked.stdout

    report = json.loads(discovery_path.read_text(encoding="utf-8"))
    target = next(item for item in report["targets"] if item.get("plan"))
    target["plan"]["roots"] = ["cell:missing"]
    broken_discovery = tmp_path / "broken-discovery.json"
    broken_discovery.write_text(json.dumps(report), encoding="utf-8")
    broken = subprocess.run(
        [str(ATLAS), "check", str(broken_discovery)],
        capture_output=True, text=True,
    )
    assert broken.returncode != 0
    assert "capability_discovery.plan_law" in broken.stdout
