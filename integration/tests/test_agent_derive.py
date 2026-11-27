"""Run the public demand compiler and its task boundary through native Atlas."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest


ROOT = Path(__file__).resolve().parents[2]
ATLAS = Path(os.environ.get("ATLAS_BIN") or ROOT / "target" / "debug" / (
    "atlas.exe" if os.name == "nt" else "atlas"
)).resolve()
UNKNOWN = "atlas.integration_missing_result/1"
VALUE = "atlas.integration_derive_value/1"
TARGET = "atlas.integration_derive_mean/1"

pytestmark = pytest.mark.skipif(not ATLAS.is_file(), reason="requires the compiled Atlas CLI")


@pytest.fixture
def atlas(tmp_path):
    caller = tmp_path / "caller"
    caller.mkdir()
    task_root = tmp_path / "tasks"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    env = dict(os.environ, ATLAS_ROOT=str(ROOT), ATLAS_WORK=str(tmp_path / "work"),
               ATLAS_WORKER=str(ROOT / "python" / "atlas_worker.py"), ATLAS_PYTHON=sys.executable,
               ATLAS_TMPDIR=str(scratch), TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch),
               ATLAS_STORE=str(tmp_path / "store"), PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    for key in ("ATLAS_MATH_METHODS", "ATLAS_COMPOSITIONS"):
        env.pop(key, None)

    def cli(*args, body=None):
        return subprocess.run([str(ATLAS), "agent", *args, "--root", str(task_root), "--json"],
                              cwd=caller, env=env, input=None if body is None else json.dumps(body),
                              text=True, encoding="utf-8", capture_output=True, timeout=120)

    return cli, env, caller


def research(id, derive, **fields):
    return {"id": id, "goal": "verify the native derive contract", "budget": 4, "derive": derive, **fields}


def success(process):
    assert process.returncode == 0, process.stderr
    return json.loads(process.stdout)


def completed_result(cli, id):
    end = time.monotonic() + 90
    while time.monotonic() < end:
        task = success(cli("show", id))
        if task["status"] == "completed":
            return success(cli("result", id, "results", "--value"))
        assert task["status"] not in {"needs_attention", "budget_exhausted"}, task
        time.sleep(0.2)
    pytest.fail(f"task {id} did not complete: {task}")


def test_derivation_and_execution_share_workspace_for_relative_math_manifest(atlas):
    cli, env, caller = atlas
    workspace = caller.parent / "workspace"
    workspace.mkdir()
    manifest = {
        "schema": "atlas.math_method_manifest/1",
        "formula_sources": [],
        "methods": [{
            "id": "math.derive_integration_mean",
            "formula": "estimator_mean",
            "ports": {"source": {"schema": VALUE, "subject_pointer": "/subject"}},
            "args": [{"port": "source", "pointer": "/samples", "role": "rows", "quantity": "sample",
                      "estimator": "declared", "unit": "scalar", "rank": 1, "axes": ["row"]}],
            "output": {"schema": TARGET, "quantity": "average", "estimator": "estimator_mean",
                       "unit": "scalar", "rank": 0, "axes": []},
        }],
    }
    (workspace / "methods.json").write_text(json.dumps(manifest), encoding="utf-8")
    env["ATLAS_MATH_METHODS"] = "methods.json"
    request = research("derive-workspace", {
        "inputs": {VALUE: {"schema": VALUE, "value": {"schema": VALUE, "subject": "review", "samples": [0.25, 0.75]}}},
        "targets": [TARGET],
    }, workspace="../workspace")
    compiled = success(cli("derive", "-", body=request))
    assert compiled["schema"] == "atlas.derivation_plan/1"
    assert compiled["plan"]["status"] == "ready", compiled["plan"]
    assert compiled["plan"]["graph"][0]["producer"] == "operation:math.derive_integration_mean"
    assert success(cli("validate", "-", body=compiled["program"]))["valid"]
    success(cli("research", "-", body=request))
    result = completed_result(cli, request["id"])
    assert result["schema"] == "atlas.derived_results/1"
    assert result["values"][TARGET]["value"] == pytest.approx(0.5)


def source_query(**limits):
    return {
        "discover": False, "targets": [VALUE], "sources": {"one": {
            "request": {"model": "synth:dense", "input_ids": [1]},
            "views": {"read": {"schema": VALUE, "consumer": {"path": ["logits"], "retain": "values"},
                               "pointer": "/values", "retained_bytes": 8}},
        }}, **limits,
    }


@pytest.mark.parametrize(("derive", "status", "unresolved"), [
    ({"discover": False, "targets": [UNKNOWN], "allow_partial": True}, "needs_input", UNKNOWN),
    (source_query(limits={"source_calls": 0}), "cost_budget", VALUE),
    (source_query(max_states=1), "search_budget", VALUE),
])
def test_nonready_derivation_returns_inspectable_json_and_does_not_submit(atlas, derive, status, unresolved):
    cli, _, _ = atlas
    request = research(f"derive-{status}", derive)
    plan = success(cli("derive", "-", body=request))["plan"]
    assert plan["status"] == status and plan["unresolved"] == [unresolved]
    rejected = cli("research", "-", body=request)
    assert rejected.returncode == 2, rejected.stderr
    assert status in rejected.stderr and unresolved in rejected.stderr
    assert cli("show", request["id"]).returncode != 0


def test_empty_targets_report_the_worker_validation_message(atlas):
    cli, _, _ = atlas
    process = cli("derive", "-", body=research("derive-empty", {"targets": []}))
    assert process.returncode == 1
    assert "supply distinct wanted products" in process.stderr


def test_selected_forward_requires_a_model_before_emitting_a_plan(atlas):
    cli, _, _ = atlas
    derive = source_query()
    del derive["sources"]["one"]["request"]["model"]
    process = cli("derive", "-", body=research("derive-incomplete-source", derive))
    assert process.returncode == 1
    assert "forward source 'one' needs its model spec" in process.stderr


def test_partial_research_requires_opt_in_and_retains_its_gap(atlas):
    cli, _, _ = atlas
    request = research("derive-partial", {
        "discover": False, "targets": [VALUE, UNKNOWN],
        "inputs": {VALUE: {"schema": VALUE, "value": {"measured": 3}}},
    })
    compiled = success(cli("derive", "-", body=request))
    assert compiled["plan"]["status"] == "partial"
    assert compiled["plan"]["unresolved"] == [UNKNOWN]
    rejected = cli("research", "-", body=request)
    assert rejected.returncode == 2 and "partial" in rejected.stderr
    assert cli("show", request["id"]).returncode != 0

    request["derive"]["allow_partial"] = True
    success(cli("research", "-", body=request))
    result = completed_result(cli, request["id"])
    assert result["values"] == {VALUE: {"measured": 3}}
    assert result["plan"]["status"] == "partial" and result["plan"]["unresolved"] == [UNKNOWN]
