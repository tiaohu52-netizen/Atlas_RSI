"""Run public archive discovery and pinned replay across native task stores."""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import fmean
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
ATLAS = Path(os.environ.get("ATLAS_BIN") or ROOT / "target" / "debug" / (
    "atlas.exe" if os.name == "nt" else "atlas"
)).resolve()
SOURCE = "atlas.integration_archive_samples/1"
MEAN = "atlas.integration_archive_mean/1"
RESULTS = "atlas.derived_results/1"
MEMBER = "/values/atlas.integration_archive_samples~11"


@pytest.fixture
def atlas(tmp_path):
    if not ATLAS.is_file():
        pytest.skip("requires the compiled Atlas CLI")
    caller = tmp_path / "external"
    caller.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    collections = tmp_path / "collections"
    collections.mkdir()
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    fallback_work = tmp_path / "fallback"
    (fallback_work / "unselected collection").mkdir(parents=True)
    env = dict(os.environ, ATLAS_BIN=str(ATLAS), ATLAS_ROOT=str(ROOT), ATLAS_PYTHON=sys.executable,
               ATLAS_WORKER=str(ROOT / "python" / "atlas_worker.py"), ATLAS_WORK=str(fallback_work),
               ATLAS_STORE=str(tmp_path / "fallback-store"), ATLAS_TMPDIR=str(runtime), TMPDIR=str(runtime),
               TMP=str(runtime), TEMP=str(runtime), PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    for key in ("ATLAS_MATH_METHODS", "ATLAS_COMPOSITIONS", "ATLAS_BACKENDS"):
        env.pop(key, None)

    def invoke(*args, body=None):
        return subprocess.run([str(ATLAS), *map(str, args)], cwd=caller, env=env,
                              input=None if body is None else json.dumps(body), capture_output=True,
                              text=True, encoding="utf-8", timeout=120)

    def agent(ledger, *args, body=None):
        return invoke("agent", *args, "--root", ledger, "--json", body=body)

    return SimpleNamespace(run=invoke, agent=agent, caller=caller, workspace=workspace,
                           collections=collections, env=env, root=tmp_path)


def value(process):
    assert process.returncode == 0, process.stderr + process.stdout
    return json.loads(process.stdout)


def completed(atlas, ledger, task_id):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        report = value(atlas.agent(ledger, "show", task_id))
        if report["status"] == "completed":
            return value(atlas.agent(ledger, "result", task_id, "results", "--value"))
        assert report["status"] not in {"needs_attention", "budget_exhausted"}, report
        time.sleep(0.2)
    pytest.fail(f"task {task_id} did not complete")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def scope(**fields):
    return {"work": "../collections", "collection": "original run", **fields}


@pytest.fixture
def original(atlas):
    original_root = atlas.collections / "original run"
    ledger = original_root / "ledger"
    store = original_root / "original store"
    data = {"schema": SOURCE, "subject": "recorded experiment", "samples": [0.25, 0.5, 1.0]}
    task_id = "recorded-samples"
    request = {"id": task_id, "workspace": "../workspace", "store": str(store), "budget": 3,
               "goal": "persist premeasured samples in the source task",
               "derive": {"discover": False, "targets": [SOURCE],
                          "inputs": {SOURCE: {"schema": SOURCE, "value": data}}}}
    value(atlas.agent(ledger, "research", "-", body=request))
    assert completed(atlas, ledger, task_id)["values"][SOURCE] == data
    receipt, = ledger.glob("tasks/*/task.json")
    original_task = json.loads(receipt.read_text(encoding="utf-8"))
    attempt = next(step for step in original_task["steps"] if step["id"] == "results")["attempts"][-1]
    object_id = attempt["binding"]["object"].removeprefix("sha256:")
    object_path = store / "objects" / object_id[:2] / object_id
    assert object_path.is_file()
    return SimpleNamespace(data=data, task=task_id, store=store, receipt=receipt, object_id=object_id,
                           object_path=object_path)


def test_inventory_explain_and_prepare_collection_respect_explicit_work(atlas):
    write(atlas.collections / "original run" / "sample.json", {"schema": SOURCE, "subject": "visible"})
    identifier = "collection:original run"
    listing = value(atlas.run("capability", "inventory", "--kind", "collection", "--work", "../collections", "--json"))
    assert {item["id"] for item in listing["entries"]} == {identifier}
    assert Path(listing["sources"]["research_collections"]["root"]).resolve() == atlas.collections
    explained = value(atlas.run("capability", "explain", identifier, "--work", "../collections", "--json"))
    assert explained["node"]["id"] == identifier
    assert explained["declaration"]["derive"]["archives"][0]["collection"] == "original run"
    assert Path(explained["declaration"]["path"]).resolve() == atlas.collections / "original run"
    prepared = value(atlas.run("capability", "prepare", identifier, "--work", "../collections", "--json"))
    argv = prepared["call"]["argv"]
    assert argv[0] == "atlas" and prepared["call"]["missing"] == []
    scan = value(atlas.run(*argv[1:]))
    assert scan["complete"] and len(scan["products"]) == 1
    assert scan["products"][0]["schema"] == SOURCE


def test_artifacts_verifies_cas_and_locates_typed_nested_members(atlas, original):
    address = ("capability", "artifacts", "original run", "--work", "../collections", "--task", original.task,
               "--step", "results", "--json")
    verified = value(atlas.run(*address, "--verify", "--schema", RESULTS, "--object", f"sha256:{original.object_id}"))
    assert verified["complete"] and verified["verification"] == "hash_checked"
    assert len(verified["products"]) == 1 and verified["products"][0]["object"] == original.object_id
    members = value(atlas.run(*address, "--verify", "--members", "--schema", SOURCE, "--pointer", MEMBER))
    assert members["complete"] and len(members["products"]) == 1
    member = members["products"][0]
    assert member["carrier_schema"] == RESULTS and member["pointer"] == MEMBER
    assert member["object"] == original.object_id

    original.object_path.write_bytes(original.object_path.read_bytes() + b" ")
    rejected = value(atlas.run(*address, "--verify", "--schema", RESULTS))
    assert not rejected["complete"] and rejected["products"] == []
    assert rejected["unavailable"][0]["object"] == original.object_id
    assert "digest mismatch" in rejected["unavailable"][0]["reason"]


def test_native_replay_from_external_workdir_writes_only_destination_store(atlas, original):
    manifest = {
        "schema": "atlas.math_method_manifest/1", "formula_sources": [], "methods": [{
            "id": "math.archive_integration_mean", "formula": "estimator_mean",
            "ports": {"source": {"schema": SOURCE, "subject_pointer": "/subject"}},
            "args": [{"port": "source", "pointer": "/samples", "role": "rows", "quantity": "sample",
                      "estimator": "declared", "unit": "scalar", "rank": 1, "axes": ["sample"]}],
            "output": {"schema": MEAN, "quantity": "mean", "estimator": "estimator_mean",
                       "unit": "scalar", "rank": 0, "axes": []},
        }],
    }
    write(atlas.workspace / "local math.json", manifest)
    atlas.env["ATLAS_MATH_METHODS"] = "local math.json"
    ledger = atlas.root / "new-ledger"
    destination = atlas.root / "destination store"
    request = {"id": "derived-mean", "goal": "recompute a previous experiment through native math", "budget": 5,
               "workspace": "../workspace", "store": str(destination),
               "derive": {"targets": [MEAN], "limits": {"source_calls": 0, "retained_bytes": 0},
                          "archives": [scope(task=original.task, step="results", schema=SOURCE, members=True,
                                             pointer=MEMBER, object=f"sha256:{original.object_id}")]}}
    original_objects = {path.relative_to(original.store) for path in original.store.rglob("*") if path.is_file()}
    compiled = value(atlas.agent(ledger, "derive", "-", body=request))
    plan = compiled["plan"]
    assert plan["status"] == "ready"
    assert plan["declared_cost"]["source_calls"] == 0
    assert [step["producer"] for step in plan["graph"]] == [f"archive:{SOURCE}", "operation:math.archive_integration_mean"]
    assert plan["graph"][0]["archive_ref"]["object"] == original.object_id
    assert not destination.exists()
    value(atlas.agent(ledger, "research", "-", body=request))
    received = completed(atlas, ledger, request["id"])
    output = received["values"][MEAN]
    assert output["subject"] == original.data["subject"]
    assert output["value"] == pytest.approx(fmean(original.data["samples"]))
    frame = value(atlas.agent(ledger, "result", request["id"], plan["graph"][0]["step"]))
    assert frame["done"]["n_forward"] == 0 and frame["done"]["output"]["value"] == original.data
    assert destination.is_dir() and destination.resolve() != original.store.resolve()
    assert {path.relative_to(original.store) for path in original.store.rglob("*") if path.is_file()} == original_objects
    assert sha256(original.object_path.read_bytes()).hexdigest() == original.object_id


def test_ambiguous_archive_requires_pin_and_does_not_submit(atlas):
    collection = atlas.collections / "original run"
    data = {"schema": SOURCE, "subject": "first"}
    write(collection / "one.json", data)
    write(collection / "two.json", dict(data, subject="second"))
    ledger = atlas.root / "new-ledger"
    request = {"id": "ambiguous-candidates", "goal": "do not infer a measurement context", "budget": 3,
               "workspace": "../workspace", "derive": {"discover": False, "targets": [SOURCE],
                                                       "archives": [scope(schema=SOURCE)]}}
    report = value(atlas.agent(ledger, "derive", "-", body=request))["plan"]
    assert report["status"] == "needs_input"
    assert len(report["archives"]["ambiguous"][SOURCE]) == 2
    assert atlas.agent(ledger, "research", "-", body=request).returncode == 2
    assert atlas.agent(ledger, "show", request["id"]).returncode != 0
    digest = sha256((collection / "one.json").read_bytes()).hexdigest()
    request["derive"]["archives"][0]["object"] = f"sha256:{digest}"
    value(atlas.agent(ledger, "research", "-", body=request))
    assert completed(atlas, ledger, request["id"])["values"][SOURCE] == data


def test_prepare_rejects_request_and_report_path_alias_before_writing(atlas):
    file = atlas.caller / "p.json"
    command = ("capability", "prepare", "worker:ping", "--work", "../collections", "--out", "p.json",
               "--write-request", "./p.json", "--json")
    assert atlas.run(*command).returncode == 2
    assert not file.exists()
    original = b'{"preserve":"existing caller data"}'
    file.write_bytes(original)
    assert atlas.run(*command).returncode == 2
    assert file.read_bytes() == original
