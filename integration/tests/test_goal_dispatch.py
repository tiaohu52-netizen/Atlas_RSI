"""Exercise the public native goal entry with selected and archived research subjects."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
ATLAS = Path(os.environ.get("ATLAS_BIN") or ROOT / "target" / "debug" / (
    "atlas.exe" if os.name == "nt" else "atlas"
)).resolve()
ATTENTION_GOAL = "注意力缓存误差上界"
ATTENTION_RESULT = "atlas.attention_cache_bound_summary/1"
CUSTOM_GOAL = "recover the litmus panel coefficient"
SAMPLE = "atlas.goal_litmus_sample/1"
PRODUCT = "atlas.goal_litmus_product/1"


@pytest.fixture
def atlas(tmp_path):
    if not ATLAS.is_file():
        pytest.skip("requires the compiled Atlas CLI")
    caller, work, scratch = (tmp_path / name for name in ("outside caller", "research work", "scratch"))
    for path in (caller, work, scratch):
        path.mkdir()
    ledger = tmp_path / "native tasks"
    env = dict(os.environ, ATLAS_BIN=str(ATLAS), ATLAS_ROOT=str(ROOT), ATLAS_WORK=str(work),
               ATLAS_WORKER=str(ROOT / "python" / "atlas_worker.py"), ATLAS_PYTHON=sys.executable,
               ATLAS_TMPDIR=str(scratch), TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch),
               ATLAS_STORE=str(tmp_path / "new store"), ATLAS_DEVICE="cpu", PYTHONDONTWRITEBYTECODE="1",
               PYTHONUTF8="1")
    for name in ("ATLAS_RESEARCH_CONTEXT", "ATLAS_RUNTIME_ROOT", "ATLAS_MATH_METHODS",
                 "ATLAS_COMPOSITIONS", "ATLAS_BACKENDS"):
        env.pop(name, None)

    def run(group, *args, body=None):
        flags = ("--root", str(ledger)) if group == "agent" else ()
        return subprocess.run([str(ATLAS), group, *map(str, args), *flags, "--json"],
                              cwd=caller, env=env, input=None if body is None else json.dumps(body),
                              text=True, encoding="utf-8", capture_output=True, timeout=180)

    return SimpleNamespace(run=run, caller=caller, work=work, ledger=ledger, env=env, root=tmp_path)


def value(process, code=0):
    assert process.returncode == code, process.stderr + process.stdout
    return json.loads(process.stdout)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def test_goal_only_uses_current_focus_from_an_external_working_directory(atlas):
    write(atlas.caller / "input.json", [1, 2])
    focus = value(atlas.run("agent", "focus", "--model", "synth:dense",
                            "--frame", "./input.json", "--device", "cpu"))
    assert focus["current"]["frame"] == {"input_ids": [1, 2]}
    assert Path(focus["path"]).resolve() == atlas.work / "atlas-context.json"
    derived = value(atlas.run("agent", "derive", "--goal", f"测量{ATTENTION_GOAL}"))["plan"]
    assert derived["status"] == "ready"
    assert derived["declared_cost"]["source_calls"] == 1
    assert derived["goal_resolution"]["context_identity"]["model"] == "synth:dense"
    assert {step["product"] for step in derived["graph"]} >= {ATTENTION_RESULT, "atlas.attention_observation/1"}
    answer = value(atlas.run("agent", "research", "--goal", ATTENTION_GOAL))
    measurement = answer["result"]["values"][ATTENTION_RESULT]
    assert measurement["defined_rows"] > 0 and measurement["subject"]["model"] == "synth:dense"
    assert measurement["subject"]["frame"] == derived["goal_resolution"]["context_identity"]["frame_id"]
    write(atlas.caller / "other focus.json", {"model": "synth:dense", "frame": {"input_ids": [2, 1]}, "device": "cpu"})
    other = value(atlas.run("agent", "derive", "--goal", ATTENTION_GOAL,
                            "--context", "./other focus.json"))["plan"]["goal_resolution"]
    assert Path(other["context_source"]).resolve() == atlas.caller / "other focus.json"
    assert other["context_identity"]["frame_id"] != measurement["subject"]["frame"]
    graph = answer["result"]["plan"]["graph"]
    calls = [
        value(atlas.run("agent", "result", answer["task"], step["step"]))["done"]["n_forward"]
        for step in graph
    ]
    assert calls == [1, 0, 0]


def test_unresolved_and_unknown_goals_are_structured_without_submitting(atlas):
    current = value(atlas.run("agent", "derive", "--goal", ATTENTION_GOAL))["plan"]
    assert current["status"] == "needs_input"
    assert current["targets"] == {}
    missing = current["goal_resolution"]["missing_conditions"]["worker:attention_observe"]
    assert {"/model", "/frame"} <= set(missing)
    original = value(atlas.run("agent", "research", "--goal", ATTENTION_GOAL, "--id", "empty-focus"), 2)
    assert original["plan"]["status"] == "needs_input"
    assert atlas.run("agent", "show", "empty-focus").returncode != 0

    unknown = value(atlas.run("agent", "research", "--goal", CUSTOM_GOAL, "--id", "unknown-goal"), 2)["plan"]
    assert unknown["status"] == "unknown_goal"
    assert unknown["unresolved"] == [CUSTOM_GOAL]
    assert ATTENTION_GOAL in unknown["goal_resolution"]["available_goals"]
    assert atlas.run("agent", "show", "unknown-goal").returncode != 0
    assert atlas.run("agent", "derive", "-", "--goal", ATTENTION_GOAL, body={}).returncode == 2
    assert atlas.run("agent", "research", "-", "--goal", ATTENTION_GOAL, body={}).returncode == 2


@pytest.fixture
def declared_goal(atlas):
    # A separate installed Worker directory publishes the method through ordinary discovery.
    worker = atlas.root / "test worker"
    worker.mkdir()
    for path in (ROOT / "python").iterdir():
        if path.is_file() and path.suffix in {".py", ".json"}:
            shutil.copyfile(path, worker / path.name)
    protocol = Path("atlas_runtime/data/worker_protocol.json")
    (atlas.root / protocol).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / protocol, atlas.root / protocol)
    atlas.env.update(ATLAS_WORKER=str(worker / "atlas_worker.py"), ATLAS_RUNTIME_ROOT=str(ROOT))
    (worker / "worker_op_goal_litmus_sample.py").write_text(f"""
operation_effect = "read"
operation_required = ["panel"]
operation_context = {{"panel": "/panel"}}
operation_source_calls = 1
operation_subject = "/subject"
operation_ports = {{"output": {SAMPLE!r}}}
operation_evidence_check = "worker_op_goal_litmus_sample:verify_sample"


def verify_sample(sample):
    if type(sample["value"]) not in (float, int):
        raise ValueError("the measured fixture value is not numeric")


def op_goal_litmus_sample(worker, request):
    sample = request["panel"]
    return [{{"done": {{"output": {{"schema": {SAMPLE!r}, "value": sample}},
                       "n_forward": 0, "device": "cpu"}}}}]
""".lstrip(), encoding="utf-8")
    (worker / "worker_op_goal_litmus_product.py").write_text(f"""
operation_effect = "pure"
operation_required = ["sample"]
operation_subject = "/subject"
operation_goals = [{CUSTOM_GOAL!r}]
operation_ports = {{"inputs": {{"sample": {{"schema": {SAMPLE!r}, "required": True}}}}, "output": {PRODUCT!r}}}


def op_goal_litmus_product(worker, request):
    sample = request["sample"]
    value = {{"schema": {PRODUCT!r}, "subject": sample["subject"], "coefficient": sample["value"] ** 2}}
    return [{{"done": {{"output": {{"schema": {PRODUCT!r}, "value": value}},
                       "n_forward": 0, "device": "cpu"}}}}]
""".lstrip(), encoding="utf-8")
    return atlas


def archive_sample(atlas, panel, number, subject=None):
    root = atlas.work / "original experiment" / panel
    store = root / "store"
    raw = json.dumps({"schema": SAMPLE, "subject": subject or {"panel": panel}, "value": number}).encode("utf-8")
    digest = sha256(raw).hexdigest()
    obj = store / "objects" / digest[:2] / digest
    obj.parent.mkdir(parents=True)
    obj.write_bytes(raw)
    write(root / "task.json", {"schema": "atlas.agent_task/1", "id": panel, "store": str(store),
                                "steps": [{"id": "sample", "attempts": [{
                                    "number": 1, "status": "ready",
                                    "request": {"kind": "worker", "request": {"op": "goal_litmus_sample"}},
                                    "binding": {"kind": "artifact", "schema": SAMPLE, "object": digest},
                                }]}]})
    return digest


def test_custom_goal_discovery_keeps_same_type_subjects_in_separate_branches(declared_goal):
    atlas = declared_goal
    references = {"east": archive_sample(atlas, "east", 2), "west": archive_sample(atlas, "west", -3)}
    report = value(atlas.run("capability", "inventory", "--kind", "goal", "--query", CUSTOM_GOAL))
    goal = next(row for row in report["entries"] if row["id"] == f"goal:{CUSTOM_GOAL}")
    assert goal["call"]["argv"][:4] == ["atlas", "agent", "research", "--goal"]
    explained = value(atlas.run("capability", "explain", f"goal:{CUSTOM_GOAL}"))
    assert any(edge["from"] == "worker:goal_litmus_product" and edge["relation"] == "answers"
               for edge in explained["incoming"])
    result = value(atlas.run("agent", "research", "--goal", f"Compute {CUSTOM_GOAL}!"))["result"]
    assert len(result["values"]) == 2
    assert {row["subject"]["panel"]: row["coefficient"] for row in result["values"].values()} == {
        "east": 4, "west": 9,
    }
    plan = result["plan"]
    assert plan["declared_cost"]["source_calls"] == 0
    scopes = plan["goal_resolution"]["subjects"]
    assert {row["subject"]["panel"]: row["archived_premises"][SAMPLE]["object"] for row in scopes} == references
    assert all(len(node["dependencies"]) == 1 for node in plan["graph"] if node["product"].endswith(PRODUCT))


def test_goal_resource_and_subject_limits_report_structured_gaps(declared_goal):
    atlas = declared_goal
    frame = {"input_ids": [1, 2]}
    request = {"id": "miss-source-budget", "goal": ATTENTION_GOAL, "budget": 16,
               "derive": {"current": {"model": "synth:dense", "frame": frame}, "limits": {"source_calls": 0}}}
    result = value(atlas.run("agent", "derive", "-", body=request))["plan"]
    assert result["status"] == "cost_budget" and result["targets"] == {}
    assert atlas.run("agent", "research", "-", body=request).returncode == 2
    assert atlas.run("agent", "show", request["id"]).returncode != 0

    archive_sample(atlas, "east", 2)
    archive_sample(atlas, "west", -3)
    request = {"id": "too-many-subjects", "goal": CUSTOM_GOAL, "budget": 16, "derive": {"max_subjects": 1}}
    result = value(atlas.run("agent", "derive", "-", body=request))["plan"]
    assert result["status"] == "subject_budget" and result["goal_resolution"]["subject_count"] == 2
    request["derive"] = {"archive_limits": {"entries": 0}}
    plan = value(atlas.run("agent", "derive", "-", body=request))["plan"]
    assert plan["status"] == "archive_budget" and plan["goal_resolution"]["archive_search"]["truncated"]
    budget = value(atlas.run("agent", "derive", "--goal", CUSTOM_GOAL, "--budget", "0"))["plan"]
    assert not budget["can_finish_in_initial_budget"] and budget["required_task_steps"] > 0
    refused = value(atlas.run("agent", "research", "--goal", CUSTOM_GOAL,
                              "--budget", "0", "--id", "zero-step-budget"), 2)["plan"]
    assert not refused["can_finish_in_initial_budget"]
    assert atlas.run("agent", "show", "zero-step-budget").returncode != 0


@pytest.mark.parametrize("incomplete", [False, True])
def test_unusable_archive_does_not_displace_the_selected_current_source(declared_goal, incomplete):
    atlas = declared_goal
    subject = {"model": "synth:dense", "revision": "fixture-revision"}
    archive_sample(atlas, "stale", "invalid", subject)
    current = {"model": subject["model"], "revision": subject["revision"],
               "panel": {"schema": SAMPLE, "subject": subject, "value": 3}}
    settings = {"current": current}
    if incomplete:
        settings["archive_limits"] = {"entries": 0}
    request = {"id": "current-fallback", "goal": CUSTOM_GOAL, "budget": 6, "derive": settings}
    plan = value(atlas.run("agent", "derive", "-", body=request))["plan"]
    assert plan["status"] == "ready" and plan["declared_cost"]["source_calls"] == 1
    assert all(not step["producer"].startswith("archive:") for step in plan["graph"])
    discovery = plan["goal_resolution"]
    if incomplete:
        assert discovery["archive_search"]["truncated"] and discovery["archive_fallback"]
    else:
        assert discovery["archive_search"]["unverified"] == 1
        assert "not numeric" in discovery["archive_search"]["issues"][0]["reason"]
