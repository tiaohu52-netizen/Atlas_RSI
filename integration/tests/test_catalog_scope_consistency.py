"""四个目录出口对同一份 discovery 的计数必须同形、同字、同数。

出口与两种口径：
- atlas capability doctor --json：默认只报 native（manifest / worker 为 null）；
- atlas capability doctor --json --probe：现场挂 worker，报 manifest 全量；
- atlas component catalog --json：同上，JSON 的数组只列 native；
- atlas agent coverage --json：同一次运行里探测 worker，报 manifest 全量；
- MCP atlas_doctor：报 manifest 全量。

恒等式是 manifest = native + worker.*。没测的量给 null 并写出原因，native 子集的数字
不挂到总数名下；四个面的 native 数在任何一种口径下都必须一致。
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading

import pytest


ROOT = Path(__file__).resolve().parents[2]
ATLAS = Path(os.environ.get("ATLAS_BIN", ROOT / "target" / "debug" / (
    "atlas.exe" if os.name == "nt" else "atlas")))

# coverage 的四个总计字段：worker 不可读时必须给 null，而不是 native 子集的数字。
TOTAL_FIELDS = ("components", "catalog_operations", "planner_eligible",
                "explicit_only_operations")

# 注册一个额外组合：目录多一条 native 操作，四个面必须同时跟着动。
DEFINITION = {
    "schema": "atlas.component_definition/1",
    "id": "probe.catalog_scope",
    "version": "1",
    "inputs": [{
        "name": "artifact", "schema": "atlas.value.json/1",
        "description": "catalog scope probe input", "required": True,
    }],
    "outputs": ["s1"],
    "steps": [{
        "id": "s1", "operation": "check.artifact",
        "inputs": {"artifact": {
            "kind": "named", "name": "artifact", "schema": "atlas.value.json/1",
        }},
    }],
    "typed_output": {"step": "s1", "schema": "atlas.check_report/1"},
    "locked_operations": {},
}

pytestmark = pytest.mark.skipif(not ATLAS.is_file(), reason="build the Atlas CLI first")


def _env(work: Path, **extra):
    env = dict(os.environ)
    for key in ("ATLAS_WORKER", "ATLAS_COMPOSITIONS", "ATLAS_BIN", "ATLAS_STORE"):
        env.pop(key, None)
    env.update({
        "ATLAS_ROOT": str(ROOT),
        "ATLAS_WORK": str(work),
        "ATLAS_STORE": str(work / "store"),
    })
    env.update({key: str(value) for key, value in extra.items()})
    return env


def _run(env, *args, timeout=900):
    return subprocess.run([str(ATLAS), *map(str, args)], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, encoding="utf-8",
                          timeout=timeout)


def _json(proc, label):
    assert proc.stdout, "%s printed nothing: %s" % (label, proc.stderr[-2000:])
    return json.loads(proc.stdout)


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _scope(document, face):
    """定位一个面的 catalog_scope。

    同一份口径可以挂在顶层 catalog_scope，也可以作为同名检查出现在 checks 里；
    两种位置都接受，但一份 JSON 里所有候选必须逐字段一致，否则就是两个口径。
    """
    candidates = []
    if isinstance(document.get("catalog_scope"), dict):
        candidates.append(document["catalog_scope"])
    candidates.extend(check for check in document.get("checks") or []
                      if check.get("name") == "catalog_scope")
    assert candidates, "%s has no catalog_scope: %s" % (
        face, json.dumps(document, ensure_ascii=False)[:2000])
    operations = {json.dumps(candidate.get("operations"), sort_keys=True)
                  for candidate in candidates}
    components = {json.dumps(candidate.get("components"), sort_keys=True)
                  for candidate in candidates}
    assert len(operations) == 1, (face, candidates)
    assert len(components) == 1, (face, candidates)
    return candidates[0]


def _mcp_tool(env, work: Path, name: str, arguments=None, timeout=900):
    """Call one MCP tool over the line-delimited stdio protocol atlas agent serve uses."""
    cwd = work / "mcp-cwd"
    cwd.mkdir(exist_ok=True)
    process = subprocess.Popen(
        [str(ATLAS), "agent", "serve"], cwd=str(cwd), env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8",
    )
    request = json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments or {}},
    }, ensure_ascii=False)
    replies = []

    def read_one():
        replies.append(process.stdout.readline())

    try:
        process.stdin.write(request + "\n")
        process.stdin.flush()
        reader = threading.Thread(target=read_one, daemon=True)
        reader.start()
        reader.join(timeout)
        assert not reader.is_alive(), "%s did not answer within %ss" % (name, timeout)
        assert replies and replies[0], "%s closed stdout: %s" % (
            name, process.stderr.read()[-2000:])
        reply = json.loads(replies[0])
        assert "error" not in reply, reply
        result = reply["result"]
        assert result["isError"] is False, result
        assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
        return result["structuredContent"]
    finally:
        try:
            process.stdin.close()
        except (BrokenPipeError, ValueError):
            pass
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _collect(work: Path, **extra):
    env = _env(work, **extra)
    faces = (
        ("capability", "doctor", "--json"),
        ("capability", "doctor", "--json", "--probe"),
        ("component", "catalog", "--json"),
        ("component", "catalog", "--json", "--probe"),
        ("agent", "coverage", "--json"),
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(faces) + 1) as pool:
        runs = [pool.submit(_run, env, *face) for face in faces]
        doctor = pool.submit(_mcp_tool, env, work, "atlas_doctor")
        capability_default, capability_probe, catalog_default, catalog_probe, coverage = [
            run.result() for run in runs]
        mcp = doctor.result()
    return {
        "env": env,
        "work": work,
        "capability": {
            "default": _json(capability_default, "capability doctor"),
            "probe": _json(capability_probe, "capability doctor --probe"),
        },
        "catalog": {
            "default": _json(catalog_default, "component catalog"),
            "probe": _json(catalog_probe, "component catalog --probe"),
        },
        "coverage": _json(coverage, "agent coverage"),
        "mcp": mcp,
        "raw": {
            "capability_default": capability_default.stdout,
            "capability_probe": capability_probe.stdout,
            "capability_default_rc": capability_default.returncode,
            "capability_probe_rc": capability_probe.returncode,
        },
    }


def _native(document):
    """每个面自己发布的 native 数；coverage 的 native 由它的 manifest 减 worker 得到。"""
    catalog = document["coverage"]["catalog"]
    operations = catalog["operation_count"] - len(catalog["worker_operations"])
    components = catalog["component_count"] - (1 if catalog["worker_mounted"] else 0)
    return {
        "capability_doctor": _scope(document["capability"]["default"], "capability_doctor")["operations"]["native"],
        "capability_doctor_probe": _scope(document["capability"]["probe"], "capability_doctor --probe")["operations"]["native"],
        "component_catalog": _scope(document["catalog"]["default"], "component catalog")["operations"]["native"],
        "component_catalog_probe": _scope(document["catalog"]["probe"], "component catalog --probe")["operations"]["native"],
        "mcp_doctor": _scope(document["mcp"], "MCP atlas_doctor")["operations"]["native"],
        "coverage": operations,
    }


def _native_components(document):
    catalog = document["coverage"]["catalog"]
    components = catalog["component_count"] - (1 if catalog["worker_mounted"] else 0)
    return {
        "capability_doctor": _scope(document["capability"]["default"], "capability_doctor")["components"]["native"],
        "capability_doctor_probe": _scope(document["capability"]["probe"], "capability_doctor --probe")["components"]["native"],
        "component_catalog": _scope(document["catalog"]["default"], "component catalog")["components"]["native"],
        "component_catalog_probe": _scope(document["catalog"]["probe"], "component catalog --probe")["components"]["native"],
        "mcp_doctor": _scope(document["mcp"], "MCP atlas_doctor")["components"]["native"],
        "coverage": components,
    }


def _measured_operations(document):
    catalog = document["coverage"]["catalog"]
    return {
        "capability_doctor_probe": _scope(document["capability"]["probe"], "capability doctor --probe")["operations"],
        "component_catalog_probe": _scope(document["catalog"]["probe"], "component catalog --probe")["operations"],
        "mcp_doctor": _scope(document["mcp"], "MCP atlas_doctor")["operations"],
        "coverage": {
            "manifest": catalog["operation_count"],
            "native": catalog["operation_count"] - len(catalog["worker_operations"]),
            "worker": len(catalog["worker_operations"]),
        },
    }


def _measured_components(document):
    catalog = document["coverage"]["catalog"]
    return {
        "capability_doctor_probe": _scope(document["capability"]["probe"], "capability doctor --probe")["components"],
        "component_catalog_probe": _scope(document["catalog"]["probe"], "component catalog --probe")["components"],
        "mcp_doctor": _scope(document["mcp"], "MCP atlas_doctor")["components"],
        "coverage": {
            "manifest": catalog["component_count"],
            "native": catalog["component_count"] - (1 if catalog["worker_mounted"] else 0),
            "worker": 1 if catalog["worker_mounted"] else 0,
        },
    }


def _face_scope(document, face):
    if face == "capability_doctor":
        return _scope(document["capability"]["default"], face)
    if face == "capability_doctor_probe":
        return _scope(document["capability"]["probe"], face)
    if face == "component_catalog":
        return _scope(document["catalog"]["default"], face)
    if face == "component_catalog_probe":
        return _scope(document["catalog"]["probe"], face)
    if face == "mcp_doctor":
        return _scope(document["mcp"], face)
    raise AssertionError("coverage publishes summary totals instead of a catalog_scope: %s" % face)


@pytest.fixture(scope="module")
def ready(tmp_path_factory):
    return _collect(tmp_path_factory.mktemp("atlas-scope-ready"))


@pytest.fixture(scope="module")
def worker_missing(tmp_path_factory):
    work = tmp_path_factory.mktemp("atlas-scope-no-worker")
    return _collect(work, ATLAS_WORKER=work / "absent-worker.py")


@pytest.fixture(scope="module")
def extra_composition(tmp_path_factory):
    work = tmp_path_factory.mktemp("atlas-scope-extra")
    raw = work / "definition.json"
    raw.write_text(json.dumps(DEFINITION, ensure_ascii=False), encoding="utf-8")
    approved = work / "compositions"
    approved.mkdir()
    defined = _run(_env(work), "component", "define", raw, "--out", approved / "probe.json")
    assert defined.returncode == 0, defined.stderr[-2000:]
    return _collect(work, ATLAS_COMPOSITIONS=approved)


def test_every_face_publishes_the_same_native_counts(ready):
    operations = _native(ready)
    components = _native_components(ready)
    assert len(set(operations.values())) == 1, operations
    assert len(set(components.values())) == 1, components

    native = operations["capability_doctor"]
    assert len(ready["catalog"]["default"]["operations"]) == native
    assert len(ready["catalog"]["default"]["components"]) == components["capability_doctor"]
    assert len(ready["catalog"]["probe"]["operations"]) == native
    assert len(ready["coverage"]["catalog"]["operations"]) == len(
        ready["coverage"]["catalog"]["worker_operations"]) + native


def test_measured_totals_are_identical_across_faces(ready):
    operations = _measured_operations(ready)
    components = _measured_components(ready)
    assert len(set(map(json.dumps, operations.values()))) == 1, operations
    assert len(set(map(json.dumps, components.values()))) == 1, components

    scope = operations["capability_doctor_probe"]
    assert scope["manifest"] == scope["native"] + scope["worker"], scope
    parts = components["capability_doctor_probe"]
    assert parts["manifest"] == parts["native"] + parts["worker"], parts

    details = [
        _face_scope(ready, face)["detail"]
        for face in ("capability_doctor_probe", "component_catalog_probe", "mcp_doctor")
    ]
    assert details[0] == details[1] == details[2], details
    identity = [
        _face_scope(ready, face)["sources"]["identity"]
        for face in ("capability_doctor_probe", "component_catalog_probe", "mcp_doctor")
    ]
    assert identity[0] == identity[1] == identity[2], identity
    assert "manifest = native + worker.*" in identity[0], identity[0]

    summary = ready["coverage"]["summary"]
    assert summary["catalog_operations"] == scope["manifest"], summary
    assert summary["components"] == components["capability_doctor_probe"]["manifest"]
    assert summary["worker_operations"] == scope["worker"]


def test_doctor_and_capability_doctor_are_byte_identical(ready):
    doctor = _run(ready["env"], "doctor", "--json")
    assert doctor.stdout == ready["raw"]["capability_default"]
    assert doctor.returncode == ready["raw"]["capability_default_rc"]
    digest = hashlib.md5(ready["raw"]["capability_default"].encode("utf-8")).hexdigest()
    assert digest == hashlib.md5(doctor.stdout.encode("utf-8")).hexdigest()


def test_doctor_and_capability_doctor_agree_with_probe(ready):
    doctor = _run(ready["env"], "doctor", "--json", "--probe")
    assert doctor.stdout == ready["raw"]["capability_probe"]
    assert doctor.returncode == ready["raw"]["capability_probe_rc"]


def test_doctor_and_capability_doctor_agree_without_a_worker(worker_missing):
    doctor = _run(worker_missing["env"], "doctor", "--json")
    assert doctor.stdout == worker_missing["raw"]["capability_default"]
    assert doctor.returncode == worker_missing["raw"]["capability_default_rc"]


def test_doctor_and_capability_doctor_agree_when_the_probe_fails(worker_missing):
    doctor = _run(worker_missing["env"], "doctor", "--json", "--probe")
    assert doctor.stdout == worker_missing["raw"]["capability_probe"]
    assert doctor.returncode == worker_missing["raw"]["capability_probe_rc"]


def test_native_only_surfaces_never_publish_a_total(ready):
    for face in ("capability_doctor", "component_catalog"):
        scope = _face_scope(ready, face)
        assert scope["operations"]["manifest"] is None, (face, scope)
        assert scope["operations"]["worker"] is None, (face, scope)
        assert scope["components"]["manifest"] is None, (face, scope)
        assert scope["components"]["worker"] is None, (face, scope)
        assert scope["reconciled"] is None, (face, scope)
        assert scope["worker_mounted"] is None, (face, scope)
        assert scope["covers"] == ["native"], (face, scope)
        assert scope["excludes"] == ["worker"], (face, scope)
        assert scope["reason"] and scope["reason"].strip(), (face, scope)
        assert "atlas agent coverage --json" in scope["reason"], (face, scope)
        assert scope.get("ok") is not True, (face, scope)
        if scope.get("status") is not None:
            assert scope["status"] == "native", (face, scope)

    summary = ready["coverage"]["summary"]
    label = summary["count_scope"]
    assert label["covers"] == ["native", "worker"], label
    assert label["excludes"] == [], label
    assert label["reason"] is None, label
    for field in TOTAL_FIELDS:
        assert isinstance(summary[field], int), (field, summary)


@pytest.mark.parametrize("face", ["capability_doctor_probe", "component_catalog_probe",
                                  "capability_doctor", "component_catalog",
                                  "coverage", "mcp_doctor"])
def test_worker_unavailable_never_publishes_a_total(worker_missing, face):
    violations = []
    if face == "coverage":
        summary = worker_missing["coverage"]["summary"]
        for field in TOTAL_FIELDS:
            if summary[field] is not None:
                violations.append("summary.%s=%r" % (field, summary[field]))
        if summary["worker_operations"] is not None:
            violations.append("summary.worker_operations=%r" % summary["worker_operations"])
        label = summary["count_scope"]
    else:
        scope = _face_scope(worker_missing, face)
        for name, value in (
            ("operations.manifest", scope["operations"]["manifest"]),
            ("operations.worker", scope["operations"]["worker"]),
            ("components.manifest", scope["components"]["manifest"]),
            ("components.worker", scope["components"]["worker"]),
        ):
            if value is not None:
                violations.append("%s=%r" % (name, value))
        label = scope

    assert not violations, "%s published a folded total: %s" % (face, violations)

    text = " ".join(_strings(label))
    assert text.strip(), (face, label)
    assert "worker" in text.lower(), (face, text[:800])

    covers = label.get("covers")
    excludes = label.get("excludes")
    if covers is not None:
        assert covers == ["native"], (face, label)
        assert excludes == ["worker"], (face, label)
    if face != "coverage":
        assert label.get("reconciled") is None, (face, label)
        assert label.get("ok") is not True, (face, label)
        if label.get("status") is not None:
            assert label["status"] == "unavailable", (face, label)
    else:
        assert label["reason"] and label["reason"].strip(), label


def test_the_failed_probe_is_not_a_passing_check(worker_missing):
    assert worker_missing["raw"]["capability_probe_rc"] == 1
    assert worker_missing["capability"]["probe"]["ok"] is False
    detail = _face_scope(worker_missing, "component_catalog_probe")["detail"]
    assert "worker 未挂载" in detail, detail


def test_numbers_follow_a_registered_composition(ready, extra_composition):
    base_operations = _native(ready)
    extended_operations = _native(extra_composition)
    base_components = _native_components(ready)
    extended_components = _native_components(extra_composition)
    for face in base_operations:
        assert extended_operations[face] == base_operations[face] + 1, (face, extended_operations)
        assert extended_components[face] == base_components[face], (face, extended_components)

    base_measured = _measured_operations(ready)
    extended_measured = _measured_operations(extra_composition)
    for face in base_measured:
        assert extended_measured[face]["native"] == base_measured[face]["native"] + 1, face
        assert extended_measured[face]["manifest"] == base_measured[face]["manifest"] + 1, face
        assert extended_measured[face]["worker"] == base_measured[face]["worker"], face

    scope = _face_scope(extra_composition, "component_catalog")
    assert len(extra_composition["catalog"]["default"]["operations"]) == scope["operations"]["native"]
    assert _face_scope(extra_composition, "capability_doctor_probe")["reconciled"] is True
    assert _face_scope(extra_composition, "component_catalog_probe")["reconciled"] is True
