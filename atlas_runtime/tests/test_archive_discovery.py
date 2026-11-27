"""Exercise scoped archive discovery and reopening against local task receipts."""
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas_runtime.archive_derivation import archive_recipes
from atlas_runtime.research_archive import TASK_SCHEMA, catalog, read_value


SCHEMA = "atlas.archive_fixture/1"
GENERIC = "application/json"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value).encode("utf-8")
    path.write_bytes(data)
    return sha256(data).hexdigest()


def write_object(store, value):
    data = json.dumps(value).encode("utf-8")
    object_id = sha256(data).hexdigest()
    path = store / "objects" / object_id[:2] / object_id
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return object_id, path


def attempt(object_id, schema=SCHEMA, number=1, status="ready"):
    return {"number": number, "status": status,
            "binding": {"kind": "artifact", "schema": schema, "object": object_id}}


def task(path, task_id, *attempts, **metadata):
    write_json(path, {"schema": TASK_SCHEMA, "id": task_id,
                      "steps": [{"id": "observe", "attempts": list(attempts)}], **metadata})


def discover(work, *scopes):
    return archive_recipes(
        {"archives": [{"work": str(work), **scope} for scope in scopes]},
        lambda name, schema: None,
    )


def reopen(recipe):
    return read_value(**recipe.request)


def test_file_and_digest_selectors_use_normalized_addresses(tmp_path):
    data = {"schema": SCHEMA, "subject": "one"}
    expected = write_json(tmp_path / "records" / "sub" / "one.json", data)
    options = {"collection": "records", "work": str(tmp_path), "schema": SCHEMA}
    queries = ["sub/one.json", "./sub/one.json"]
    if os.name == "nt":
        queries.append(r"sub\one.json")
    for file in queries:
        for digest in (expected, f"sha256:{expected}"):
            report = catalog(dict(options, file=file, object=digest))
            assert report["complete"]
            assert [ref["file"] for ref in report["products"]] == ["sub/one.json"]
            assert report["products"][0]["object"] == expected
            assert read_value(tmp_path, report["products"][0]) == data
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        catalog(dict(options, object="short"))


def test_missing_and_corrupt_objects_are_excluded_even_when_pinned(tmp_path):
    root = tmp_path / "records"
    data = {"schema": SCHEMA, "subject": "original"}
    original, stored = write_object(root / "store", data)
    missing = "a" * 64
    task(root / "tasks" / "task.json", "t", attempt(missing), attempt(original, number=2))
    stored.write_text('{"schema":"atlas.archive_fixture/1","subject":"replaced"}', encoding="utf-8")
    plain = catalog({"collection": "records", "work": str(tmp_path), "schema": SCHEMA})
    assert plain["verification"] == "task_bindings_from_receipts" and len(plain["products"]) == 2
    for object_id in (missing, original):
        recipes, report = discover(tmp_path, {"collection": "records", "schema": SCHEMA,
                                               "object": f"sha256:{object_id}", "members": True})
        scan = report["scans"][0]
        assert not recipes and not scan["complete"] and not scan["matches"]
        assert [row["object"] for row in scan["unavailable"]] == [object_id]
    recipes, report = discover(tmp_path, {"collection": "records", "schema": SCHEMA})
    assert not recipes and len(report["scans"][0]["unavailable"]) == 2


def test_identical_observation_uses_verified_locator_and_distinct_values_are_ambiguous(tmp_path):
    data = {"schema": SCHEMA, "subject": "available"}
    object_id, _ = write_object(tmp_path / "first" / "store", data)
    task(tmp_path / "first" / "tasks" / "one.json", "one", attempt(object_id))
    task(tmp_path / "first" / "tasks" / "copy.json", "copy", attempt(object_id))
    task(tmp_path / "second" / "tasks" / "missing.json", "missing", attempt(object_id))
    first = {"collection": "first", "schema": SCHEMA}
    second = {"collection": "second", "schema": SCHEMA}
    recipes, report = discover(tmp_path, first, second)
    assert len(recipes) == 1 and not report["ambiguous"]
    assert report["scans"][0]["matches"] == 2
    assert report["scans"][1]["matches"] == 0 and report["scans"][1]["unavailable"]
    assert reopen(recipes[0]) == data

    distinct, _ = write_object(tmp_path / "second" / "store", {"schema": SCHEMA, "subject": "distinct"})
    task(tmp_path / "second" / "tasks" / "other.json", "other", attempt(distinct))
    recipes, report = discover(tmp_path, first, second)
    assert not recipes
    assert {ref["object"] for ref in report["ambiguous"][SCHEMA]} == {object_id, distinct}


def test_incomplete_scan_withholds_candidates_for_same_product(tmp_path):
    available = {"schema": SCHEMA, "subject": "candidate"}
    pinned = write_json(tmp_path / "intact" / "one.json", available)
    write_json(tmp_path / "bounded" / "one.json", {"schema": SCHEMA, "subject": "earlier"})
    write_json(tmp_path / "bounded" / "two.json", {"schema": SCHEMA, "subject": "later"})
    bounded = {"collection": "bounded", "schema": SCHEMA, "max_entries": 1}
    intact = {"collection": "intact", "schema": SCHEMA}
    recipes, report = discover(tmp_path, bounded, intact)
    assert not recipes and report["withheld_for_incomplete_scans"] == [SCHEMA]
    assert not report["scans"][0]["enumeration_complete"] and report["scans"][1]["complete"]
    recipes, report = discover(tmp_path, dict(bounded, product="separate"), dict(intact, object=pinned))
    assert len(recipes) == 1 and reopen(recipes[0]) == available
    assert report["withheld_for_incomplete_scans"] == []

    # A bounded scan may use a verified hit when the requested object is already pinned.
    early = tmp_path / "bounded" / "one.json"
    write_json(tmp_path / "bounded" / "large.json", {"schema": SCHEMA, "padding": "..." * 100})
    recipes, report = discover(tmp_path, {"collection": "bounded", "schema": SCHEMA, "max_file_bytes": 100,
                                          "object": sha256(early.read_bytes()).hexdigest()})
    assert not report["scans"][0]["complete"]
    assert len(recipes) == 1 and reopen(recipes[0])["subject"] == "earlier"


def test_content_store_shards_do_not_consume_the_scan_budget(tmp_path):
    root = tmp_path / "records"
    for index in range(12):
        write_object(root / "store", {"opaque": index})
    result = {"schema": SCHEMA, "subject": "stored metadata"}
    write_json(root / "tasks" / "result.json", result)
    report = catalog({"work": str(tmp_path), "collection": "records", "max_entries": 7})
    assert report["enumeration_complete"] and report["entries_pending_lower_bound"] == 0
    assert len(report["products"]) == 1
    assert read_value(tmp_path, report["products"][0]) == result
    write_json(root / "objects" / "ab" / "typed-metadata.json", dict(result, subject="normal folder"))
    report = catalog({"work": str(tmp_path), "collection": "records"})
    assert report["enumeration_complete"]
    assert {ref["file"] for ref in report["products"]} == {"tasks/result.json", "objects/ab/typed-metadata.json"}


def test_malformed_and_older_tasks_do_not_obscure_valid_receipts(tmp_path):
    root = tmp_path / "records"
    write_json(root / "00-bad.json", {"schema": TASK_SCHEMA, "id": "bad", "steps": [None]})
    task(root / "01-old.json", "old", {"number": 1, "status": "ready", "artifact": "out.ndjson",
                                      "result_schema": SCHEMA, "has_output": True})
    data = {"schema": SCHEMA, "subject": "ready"}
    object_id, _ = write_object(root / "store", data)
    task(root / "02-ready.json", "ready", attempt("f" * 64, status="error"), attempt(object_id, number=2))
    report = catalog({"collection": "records", "work": str(tmp_path), "verify": True})
    assert report["skipped"][0]["file"] == "00-bad.json" and not report["complete"]
    assert [(ref["task"], ref["attempt"]) for ref in report["products"]] == [("ready", 2)]
    old = catalog({"collection": "records", "work": str(tmp_path), "file": "01-old.json", "verify": True})
    assert old["complete"] and not old["products"]
    recipes, _ = discover(tmp_path, {"collection": "records", "object": object_id, "attempt": 2})
    assert len(recipes) == 1 and reopen(recipes[0]) == data


def test_nested_member_of_generic_task_and_document_keeps_escaped_pointer(tmp_path):
    value = {"schema": SCHEMA, "subject": "nested"}
    carrier = {"list/~elements": [None, {"entry": value}]}
    pointer = "/list~1~0elements/1/entry"
    root = tmp_path / "records"
    object_id, _ = write_object(root / "store", carrier)
    task(root / "task.json", "one", attempt(object_id, schema=GENERIC))
    doc_id = write_json(root / "doc.json", carrier)
    query = {"work": str(tmp_path), "collection": "records", "schema": SCHEMA, "members": True, "pointer": pointer}
    report = catalog(query)
    assert report["complete"]
    assert [(ref["kind"], ref["object"]) for ref in report["products"]] == [("document", doc_id), ("task", object_id)]
    for ref in report["products"]:
        assert ref["carrier_schema"] == GENERIC and ref["pointer"] == pointer
        assert read_value(tmp_path, ref) == value
        with pytest.raises(ValueError, match="requested schema"):
            read_value(tmp_path, dict(ref, schema="atlas.unrelated/1"))
    recipes, _ = discover(tmp_path, {k: v for k, v in dict(query, kind="task").items() if k != "work"})
    assert len(recipes) == 1 and reopen(recipes[0]) == value


def test_reopening_rejects_mutated_documents_objects_and_attempt_receipts(tmp_path):
    data = {"schema": SCHEMA, "subject": "before"}
    changed = {"schema": SCHEMA, "subject": "after"}
    root = tmp_path / "records"
    document = root / "document.json"
    write_json(document, data)
    object_id, object_path = write_object(root / "store", data)
    receipt = root / "task.json"
    task(receipt, "one", attempt(object_id))
    opts = {"work": str(tmp_path), "collection": "records", "verify": True}
    refs = {ref["kind"]: ref for ref in catalog(opts)["products"]}
    assert all(read_value(tmp_path, ref) == data for ref in refs.values())
    write_json(document, changed)
    with pytest.raises(ValueError, match="document identity or type changed"):
        read_value(tmp_path, refs["document"])
    original = object_path.read_bytes()
    write_json(object_path, changed)
    with pytest.raises(ValueError, match="recorded SHA-256"):
        read_value(tmp_path, refs["task"])
    object_path.write_bytes(original)
    with pytest.raises(ValueError, match="selected read budget"):
        read_value(tmp_path, refs["task"], max_bytes=len(original))
    replacement, _ = write_object(root / "store", changed)
    task(receipt, "one", attempt(replacement))
    with pytest.raises(ValueError, match="no unique successful attempt"):
        read_value(tmp_path, refs["task"])
    task(receipt, "one", attempt(object_id), attempt(object_id))
    with pytest.raises(ValueError, match="invalid task attempt"):
        read_value(tmp_path, refs["task"])
    recipes, report = discover(tmp_path, {"collection": "records", "kind": "task", "object": object_id})
    assert not recipes
    assert report["scans"][0]["skipped"][0]["file"] == "task.json"


def test_compile_resolves_relative_archive_store_against_task_workspace(tmp_path, monkeypatch):
    from atlas_runtime import paths

    repository = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(repository / "python"))
    import worker_op_derive_program
    import worker_protocol

    caller = tmp_path / "caller"
    workspace = tmp_path / "workspace"
    caller.mkdir()
    workspace.mkdir()
    value = {"schema": SCHEMA, "subject": "workspace-specific"}
    store = workspace / "archive store"
    object_id, _ = write_object(store, value)
    task(workspace / "research" / "records" / "task.json", "one", attempt(object_id))
    commands = {"component": {"operations": []}, "agent": {"planner": {"eligible": []}}}

    def installed(args, *, cwd, **kwargs):
        assert args[0] == "atlas-test"
        assert Path(cwd) == workspace
        return SimpleNamespace(returncode=0, stdout=json.dumps(commands[args[1]]).encode("utf8"))

    monkeypatch.setattr(worker_op_derive_program.subprocess, "run", installed)
    monkeypatch.setattr(worker_protocol, "operation_index", lambda **kwargs: [])
    monkeypatch.setattr(paths, "native_executable", lambda: "atlas-test")
    monkeypatch.chdir(caller)
    request = {"research": {"id": "archive-binding", "goal": "archive binding", "budget": 4,
                            "derive": {"archives": [{"work": "research", "collection": "records",
                                                    "store": "archive store", "schema": SCHEMA,
                                                    "max_file_bytes": 2048}], "targets": [SCHEMA]}},
               "catalog_workspace": str(workspace), "archive_root": str(caller)}
    compiled = worker_op_derive_program.op_derive_program(None, request)[0]["done"]["output"]["value"]
    assert compiled["plan"]["status"] == "ready"
    step = compiled["program"]["steps"][0]["request"]
    assert step["op"] == "archive_read"
    assert Path(step["store"]) == store and Path(step["work"]) == workspace / "research"
    assert step["max_bytes"] == 2048
    assert read_value(**{key: field for key, field in step.items() if key != "op"}) == value
