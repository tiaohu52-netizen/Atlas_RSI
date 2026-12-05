"""One extraction, shared artifacts, read-only consumers.

The worker op captures two taps in one forward and writes a measurement
session. The CLI consumer plan then runs two catalog steps over the same
session artifacts. The consumer command never starts the worker; its recorded
``forwards`` stays 1.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import types

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKER_PATH = ROOT / "python" / "atlas_worker.py"
ATLAS = ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")


def load_worker():
    spec = importlib.util.spec_from_file_location("atlas_worker_measurement_e2e", WORKER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner():
    worker = load_worker()
    args = types.SimpleNamespace(device="cpu", snapshot_id="measurement-e2e", rowset="",
                                 cut=0, n=1, rows="", template="", tokenizer="",
                                 seg_names="", guard_pct=92.0)
    return worker.Worker(args)


def declaration():
    return {
        "schema": "atlas.capture.taps/1",
        "taps": [
            {
                "id": "mlp0",
                "tensor": "model.layers.0.mlp.down_proj",
                "selectors": [{"axis": "batch", "index": {"at": 0}}],
                "when": {"event": "forward", "phase": "before"},
                "payload": {"mode": "summary", "max_bytes": 0},
                "summary": ["mean", "norm", "shape", "numel"],
                "meta": {},
            },
            {
                "id": "mlp0_in",
                "tensor": "model.layers.0.mlp",
                "selectors": [{"axis": "batch", "index": {"at": 0}}],
                "when": {"event": "forward", "phase": "before"},
                "payload": {"mode": "summary", "max_bytes": 0},
                "summary": ["mean", "norm", "shape"],
                "meta": {"direction": "input"},
            },
            {
                "id": "head",
                "tensor": "lm_head",
                "selectors": [{"axis": "batch", "index": {"at": 0}}],
                "when": {"event": "forward", "phase": "before"},
                "payload": {"mode": "summary", "max_bytes": 0},
                "summary": ["mean", "norm"],
                "meta": {},
            },
        ],
        "interventions": [],
        "hardware": [],
    }


def test_measurement_capture_is_one_forward_and_writes_session(runner, tmp_path):
    out = runner.handle({
        "op": "measurement",
        "mode": "capture",
        "model": "synth:dense",
        "input_ids": [1, 2, 3, 4],
        "capture": declaration(),
        "out": str(tmp_path),
        "device": "cpu",
    })
    session = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))
    assert session["schema"] == "atlas.measurement_session/1"
    assert session["forwards"] == 1
    assert session["status"] == "ready"
    assert [item["id"] for item in session["artifacts"]] == ["mlp0", "mlp0_in", "head"]
    assert all(item["status"] == "observed" for item in session["artifacts"])
    assert all(item["shape"] for item in session["artifacts"])
    input_tap = next(item for item in session["artifacts"] if item["id"] == "mlp0_in")
    assert input_tap["meta"]["frame"] == "input"
    assert out[-1]["done"]["n_forward"] == 1
    assert out[-1]["done"]["session"] == session["id"]
    assert out[-1]["done"]["output"] == {
        "schema": "atlas.measurement_session/1", "value": session,
    }

    with pytest.raises(RuntimeError, match="already|already extracted|已经提取"):
        runner.handle({
            "op": "measurement",
            "mode": "capture",
            "model": "synth:dense",
            "input_ids": [1, 2, 3, 4],
            "capture": declaration(),
            "out": str(tmp_path),
            "device": "cpu",
        })


def test_input_tap_does_not_change_logits(runner, tmp_path):
    import torch

    loaded = runner.load("synth:dense")
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
        before = loaded.model(input_ids=ids).logits.detach().clone()
    runner.handle({
        "op": "measurement",
        "mode": "capture",
        "model": "synth:dense",
        "input_ids": [1, 2, 3, 4],
        "capture": declaration(),
        "out": str(tmp_path),
        "device": "cpu",
    })
    with torch.no_grad():
        after = loaded.model(input_ids=ids).logits.detach().clone()
    assert torch.equal(before, after)


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_cli_measurement_run_consumes_without_worker(tmp_path):
    probe = subprocess.run([str(ATLAS), "measurement", "--help"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        pytest.skip("atlas binary predates the measurement command; rebuild first")

    session_path = tmp_path / "session.json"
    run_path = tmp_path / "run.json"
    plan_path = tmp_path / "plan.json"
    env = os.environ.copy()
    env["ATLAS_ROOT"] = str(ROOT)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "atlas_runtime"), str(ROOT / "python"),
         env.get("PYTHONPATH", "")]
    )
    capture_path = tmp_path / "capture.json"
    capture_path.write_text(json.dumps(declaration()), encoding="utf-8")
    capture = subprocess.run(
        [str(ATLAS), "measurement", "capture",
         "--dir", str(tmp_path / "capture"),
         "--model", "synth:dense",
         "--input-ids", "[1,2,3]",
         "--capture", str(capture_path),
         "--out", str(session_path)],
        capture_output=True, text=True, env=env,
    )
    if capture.returncode != 0:
        pytest.fail("measurement capture failed:\n%s\n%s" % (capture.stdout, capture.stderr))
    assert session_path.exists()

    session = json.loads(session_path.read_text(encoding="utf-8"))
    plan = {
        "schema": "atlas.measurement_plan/1",
        "id": "two-consumers",
        "session": session["id"],
        "steps": [
            {
                "id": "check_a",
                "operation": "check.artifact",
                "inputs": {"artifact": "artifact:mlp0"},
                "output_schema": "atlas.check_report/1",
                "effect": "read",
            },
            {
                "id": "check_b",
                "operation": "check.artifact",
                "inputs": {"artifact": "artifact:head"},
                "output_schema": "atlas.check_report/1",
                "effect": "read",
            },
            {
                "id": "chain",
                "operation": "check.artifact",
                "inputs": {"artifact": "cell:check_a"},
                "output_schema": "atlas.check_report/1",
                "effect": "read",
            },
        ],
        "roots": ["check_a", "check_b", "chain"],
    }
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    run = subprocess.run(
        [str(ATLAS), "measurement", "run",
         "--session", str(session_path),
         "--plan", str(plan_path),
         "--out", str(run_path)],
        capture_output=True, text=True, env=env,
    )
    if run.returncode != 0:
        pytest.fail("measurement run failed:\n%s\n%s" % (run.stdout, run.stderr))
    result = json.loads(run_path.read_text(encoding="utf-8"))
    assert result["forwards"] == 1
    assert result["complete"] is True
    assert [result["steps"][name]["status"] for name in ("check_a", "check_b", "chain")] == [
        "ready", "ready", "ready"
    ]

    route_path = tmp_path / "route.json"
    route = subprocess.run(
        [str(ATLAS), "measurement", "route",
         "--session", str(session_path),
         "--want", "atlas.check_report/1",
         "--out", str(route_path)],
        capture_output=True, text=True, env=env,
    )
    if route.returncode != 0:
        pytest.fail("measurement route failed:\n%s\n%s" % (route.stdout, route.stderr))
    candidates = json.loads(route_path.read_text(encoding="utf-8"))["candidates"]
    check = [item for item in candidates if item["operation"] == "check.artifact"]
    assert check and check[0]["missing"] == 0

    auto_plan_path = tmp_path / "auto_plan.json"
    auto_run_path = tmp_path / "auto_run.json"
    ambiguous = subprocess.run(
        [str(ATLAS), "measurement", "plan",
         "--session", str(session_path),
         "--want", "atlas.check_report/1",
         "--top-k", "2",
         "--out", str(auto_plan_path)],
        capture_output=True, text=True, env=env,
    )
    assert ambiguous.returncode != 0
    assert "3 candidate artifact values" in ambiguous.stderr
    assert "artifact:mlp0" in ambiguous.stderr
    assert "--bindings" in ambiguous.stderr

    bad_bindings_path = tmp_path / "bad-bindings.json"
    bad_bindings_path.write_text(
        json.dumps({"atlas.value.json/1": "artifact:nope"}), encoding="utf-8")
    bad_binding = subprocess.run(
        [str(ATLAS), "measurement", "plan",
         "--session", str(session_path),
         "--want", "atlas.check_report/1",
         "--bindings", str(bad_bindings_path),
         "--out", str(auto_plan_path)],
        capture_output=True, text=True, env=env,
    )
    assert bad_binding.returncode != 0
    assert "无法解析" in bad_binding.stderr

    plan_bindings_path = tmp_path / "plan-bindings.json"
    plan_bindings_path.write_text(
        json.dumps({"atlas.value.json/1": "artifact:mlp0"}), encoding="utf-8")
    auto = subprocess.run(
        [str(ATLAS), "measurement", "plan",
         "--session", str(session_path),
         "--want", "atlas.check_report/1",
         "--top-k", "2",
         "--bindings", str(plan_bindings_path),
         "--out", str(auto_plan_path)],
        capture_output=True, text=True, env=env,
    )
    if auto.returncode != 0:
        pytest.fail("measurement plan failed:\n%s\n%s" % (auto.stdout, auto.stderr))
    generated = json.loads(auto_plan_path.read_text(encoding="utf-8"))
    assert generated["schema"] == "atlas.measurement_plan/1"
    assert generated["steps"] and generated["roots"]
    assert all(
        step["inputs"]["artifact"] == "artifact:mlp0"
        for step in generated["steps"]
    )
    auto_run = subprocess.run(
        [str(ATLAS), "measurement", "run",
         "--session", str(session_path),
         "--plan", str(auto_plan_path),
         "--out", str(auto_run_path)],
        capture_output=True, text=True, env=env,
    )
    if auto_run.returncode != 0:
        pytest.fail("auto measurement run failed:\n%s\n%s" % (auto_run.stdout, auto_run.stderr))
    auto_result = json.loads(auto_run_path.read_text(encoding="utf-8"))
    assert auto_result["forwards"] == 1
    assert auto_result["complete"] is True

    ensemble_path = tmp_path / "ensemble.json"
    combine = subprocess.run(
        [str(ATLAS), "measurement", "combine",
         "--session", str(session_path),
         "--run", str(run_path),
         "--policy", "record",
         "--out", str(ensemble_path)],
        capture_output=True, text=True, env=env,
    )
    if combine.returncode != 0:
        pytest.fail("measurement combine failed:\n%s\n%s" % (combine.stdout, combine.stderr))
    ensemble = json.loads(ensemble_path.read_text(encoding="utf-8"))
    assert ensemble["policy"] == "record"
    assert {item["step"] for item in ensemble["members"]} == {"check_a", "check_b", "chain"}
    assert ensemble["complete"] is True

    selected_path = tmp_path / "ensemble_selected.json"
    selected = subprocess.run(
        [str(ATLAS), "measurement", "combine",
         "--session", str(session_path),
         "--run", str(run_path),
         "--policy", "select",
         "--select", "check_b",
         "--out", str(selected_path)],
        capture_output=True, text=True, env=env,
    )
    if selected.returncode != 0:
        pytest.fail("measurement select failed:\n%s\n%s" % (selected.stdout, selected.stderr))
    chosen = json.loads(selected_path.read_text(encoding="utf-8"))
    assert chosen["selected"] == "check_b"
    assert chosen["value"] == next(
        item["value"] for item in chosen["members"] if item["step"] == "check_b"
    )


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_discover_and_run_from_real_session(runner, tmp_path):
    runner.handle({
        "op": "measurement",
        "mode": "capture",
        "model": "synth:dense",
        "input_ids": [1, 2, 3, 4],
        "capture": declaration(),
        "out": str(tmp_path),
        "device": "cpu",
    })
    session_path = tmp_path / "session.json"
    session = json.loads(session_path.read_text(encoding="utf-8"))
    assert session["forwards"] == 1

    discovery_path = tmp_path / "discovery.json"
    discovery = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--session", str(session_path),
         "--depth", "2",
         "--limit", "100",
         "--out", str(discovery_path)],
        capture_output=True, text=True,
    )
    if discovery.returncode != 0:
        pytest.fail("capability discovery failed:\n%s\n%s" % (
            discovery.stdout, discovery.stderr))
    report = json.loads(discovery_path.read_text(encoding="utf-8"))
    assert report["meta"]["source_session"] == session["id"]
    targets = {item["schema"]: item for item in report["targets"]}
    assert "atlas.check_report/1" in targets
    assert targets["atlas.check_report/1"]["plan"]["meta"]["session"]["ambiguous"] == [
        "atlas.value.json/1"
    ]
    plan_inputs = [item["name"] for item in targets["atlas.check_report/1"]["plan"]["inputs"]]
    assert "atlas.value.json/1" in plan_inputs

    run_path = tmp_path / "run.json"
    check_bindings_path = tmp_path / "check-bindings.json"
    check_bindings_path.write_text(
        json.dumps({"atlas.value.json/1": "artifact:mlp0"}), encoding="utf-8")
    run = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--discovery", str(discovery_path),
         "--target", "atlas.check_report/1",
         "--session", str(session_path),
         "--bindings", str(check_bindings_path),
         "--out", str(run_path)],
        capture_output=True, text=True,
    )
    if run.returncode != 0:
        pytest.fail("capability run failed:\n%s\n%s" % (run.stdout, run.stderr))
    result = json.loads(run_path.read_text(encoding="utf-8"))
    assert result["complete"] is True
    assert result["source_session"] == session["id"]
    assert result["root_schemas"] == {"n1": "atlas.check_report/1"}
    assert result["input_sources"]["atlas.value.json/1"] == "binding:artifact:mlp0"
    assert result["steps"]["n1"]["status"] == "ready"

    after = json.loads(session_path.read_text(encoding="utf-8"))
    assert after["forwards"] == 1


def local_model(name):
    root = os.environ.get("ATLAS_MODELS_DIR")
    if not root:
        return None
    candidate = Path(root) / name
    return candidate if candidate.is_dir() else None


SMOL_MODEL = local_model("SmolLM2-135M")


@pytest.mark.skipif(SMOL_MODEL is None, reason="缺少本地 SmolLM2-135M（设 ATLAS_MODELS_DIR）")
@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_real_smol_session_feeds_capability_run(tmp_path):
    env = os.environ.copy()
    env["ATLAS_ROOT"] = str(ROOT)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "atlas_runtime"), str(ROOT / "python"),
         env.get("PYTHONPATH", "")]
    )
    declaration = {
        "schema": "atlas.capture.taps/1",
        "taps": [
            {
                "id": "mlp0",
                "tensor": "model.layers.0.mlp.down_proj",
                "selectors": [{"axis": "batch", "index": {"at": 0}}],
                "when": {"event": "forward", "phase": "before"},
                "payload": {"mode": "summary", "max_bytes": 0},
                "summary": ["mean", "norm", "shape", "numel"],
                "meta": {},
            },
            {
                "id": "head",
                "tensor": "lm_head",
                "selectors": [{"axis": "batch", "index": {"at": 0}}],
                "when": {"event": "forward", "phase": "before"},
                "payload": {"mode": "summary", "max_bytes": 0},
                "summary": ["mean", "norm"],
                "meta": {},
            },
        ],
        "interventions": [],
        "hardware": [],
    }
    capture_path = tmp_path / "capture.json"
    capture_path.write_text(json.dumps(declaration), encoding="utf-8")
    session_path = tmp_path / "session.json"
    capture = subprocess.run(
        [str(ATLAS), "measurement", "capture",
         "--dir", str(tmp_path / "capture"),
         "--model", "hf:" + str(SMOL_MODEL),
         "--input-ids", "[1,2,3,4]",
         "--capture", str(capture_path),
         "--device", "cpu",
         "--out", str(session_path)],
        capture_output=True, text=True, env=env,
    )
    if capture.returncode != 0:
        pytest.fail("real capture failed:\n%s\n%s" % (capture.stdout, capture.stderr))
    session = json.loads(session_path.read_text(encoding="utf-8"))
    assert session["forwards"] == 1
    assert session["artifacts"]
    assert all(item["status"] == "observed" for item in session["artifacts"])

    discovery_path = tmp_path / "discovery.json"
    discovery = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--session", str(session_path),
         "--depth", "2",
         "--limit", "100",
         "--out", str(discovery_path)],
        capture_output=True, text=True, env=env,
    )
    if discovery.returncode != 0:
        pytest.fail("real-session discovery failed:\n%s\n%s" % (
            discovery.stdout, discovery.stderr))
    report = json.loads(discovery_path.read_text(encoding="utf-8"))
    targets = {item["schema"]: item for item in report["targets"]}
    assert "atlas.check_report/1" in targets
    assert targets["atlas.check_report/1"]["plan"]["meta"]["session"]["ambiguous"] == [
        "atlas.value.json/1"
    ]

    run_path = tmp_path / "run.json"
    check_bindings_path = tmp_path / "check-bindings.json"
    check_bindings_path.write_text(
        json.dumps({"atlas.value.json/1": "artifact:mlp0"}), encoding="utf-8")
    run = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--discovery", str(discovery_path),
         "--target", "atlas.check_report/1",
         "--session", str(session_path),
         "--bindings", str(check_bindings_path),
         "--out", str(run_path)],
        capture_output=True, text=True, env=env,
    )
    if run.returncode != 0:
        pytest.fail("real-session run failed:\n%s\n%s" % (run.stdout, run.stderr))
    result = json.loads(run_path.read_text(encoding="utf-8"))
    assert result["complete"] is True
    assert result["source_session"] == session["id"]
    assert result["evaluations"] == 1
    assert result["input_sources"]["atlas.value.json/1"] == "binding:artifact:mlp0"
    assert result["steps"]["n1"]["status"] == "ready"

    after = json.loads(session_path.read_text(encoding="utf-8"))
    assert after["forwards"] == 1

    ledger_plan_path = tmp_path / "ledger-plan.json"
    ledger_plan = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.role_build_request/1,atlas.query_candidates/1,atlas.value.number/1",
         "--to", "atlas.query_plan/1",
         "--out", str(ledger_plan_path)],
        capture_output=True, text=True, env=env,
    )
    if ledger_plan.returncode != 0:
        pytest.fail("ledger plan failed:\n%s\n%s" % (
            ledger_plan.stdout, ledger_plan.stderr))
    ledger_inputs = {
        "atlas.role_build_request/1": {
            "schema": "atlas.role_build_request/1",
            "artifacts": [{
                "schema": "atlas.role/1",
                "model": "hf:test/model",
                "corpus": "en_general",
                "cond_threshold": 100.0,
                "variables": [],
                "tasks": [],
                "data": [],
            }],
            "cond_threshold": 100.0,
            "replicas": ["seed:0"],
        },
        "atlas.query_candidates/1": {
            "schema": "atlas.query_candidates/1",
            "unit": "forward",
            "queries": [{
                "id": "q1",
                "kind": "measurement",
                "cost": {"unit": "forward", "n": 1.0},
                "shrink": 0.5,
            }],
        },
    }
    ledger_inputs_path = tmp_path / "ledger-inputs.json"
    ledger_inputs_path.write_text(json.dumps(ledger_inputs), encoding="utf-8")
    bindings_path = tmp_path / "ledger-bindings.json"
    bindings_path.write_text(
        json.dumps({"atlas.value.number/1": "artifact:mlp0#/summary/norm"}),
        encoding="utf-8",
    )
    ledger_run_path = tmp_path / "ledger-run.json"
    ledger_run = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(ledger_plan_path),
         "--inputs", str(ledger_inputs_path),
         "--session", str(session_path),
         "--bindings", str(bindings_path),
         "--out", str(ledger_run_path)],
        capture_output=True, text=True, env=env,
    )
    if ledger_run.returncode != 0:
        pytest.fail("ledger session run failed:\n%s\n%s" % (
            ledger_run.stdout, ledger_run.stderr))
    ledger_result = json.loads(ledger_run_path.read_text(encoding="utf-8"))
    assert ledger_result["complete"] is True
    assert ledger_result["evaluations"] == 3
    assert ledger_result["source_session"] == session["id"]
    assert ledger_result["input_sources"]["atlas.value.number/1"] == (
        "binding:artifact:mlp0#/summary/norm"
    )
    assert [step["operation"] for step in ledger_result["steps"].values()] == [
        "ledger.build_role", "ledger.build_report", "ledger.plan_queries"
    ]
    assert all(step["status"] == "ready" for step in ledger_result["steps"].values())
    final = json.loads(session_path.read_text(encoding="utf-8"))
    assert final["forwards"] == 1
