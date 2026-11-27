"""The replay source is a verified object in a fresh task store."""

from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

from examples.reuse_shared_forward import GOAL, LAW, archive_law, prepare, verify
from examples.shared_forward_research import read, save


@pytest.fixture
def archive(tmp_path):
    root = tmp_path / "first"
    root.mkdir()
    law = {"schema": LAW, "subject": "held-context", "labels": ["a", "b"]}
    payload = json.dumps(law).encode("utf-8")
    digest = sha256(payload).hexdigest()
    store = root / "store"
    obj = store / "objects" / digest[:2] / digest
    obj.parent.mkdir(parents=True)
    obj.write_bytes(payload)
    task = root / "task.json"
    binding = {"kind": "artifact", "schema": LAW, "object": digest}
    save(task, {"id": "original-panel", "store": str(store)})
    save(root / "attempts.json", {"task": str(task), "bindings": {"derived": binding}})
    save(root / "research.json", {"derive": {
        "inputs": {GOAL: {"schema": GOAL, "value": {"probabilities": {"a": 0.4, "b": 0.6}}}},
        "sources": {"original": {"request": {"model": "supplied-only-to-original-panel"}}},
    }})
    return root, obj, binding


def test_archive_law_rejects_modified_bytes(archive):
    source, obj, _ = archive
    obj.write_bytes(obj.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="content address"):
        archive_law(source)


def test_replay_copies_exactly_one_object_and_has_no_source(tmp_path, archive, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    executable = Path(os.environ.get("ATLAS_BIN", root / "target" / "debug" / (
        "atlas.exe" if os.name == "nt" else "atlas"
    )))
    if not executable.is_file():
        pytest.skip("set ATLAS_BIN to the available native store CLI")
    monkeypatch.setenv("ATLAS_BIN", str(executable))
    source, obj, binding = archive
    saved = obj.read_bytes()
    destination = tmp_path / "replay"
    prepare(source, destination, "different-target", {"a": 0.1, "b": 0.9}, 1e-11, 50)
    request = read(destination / "research.json")
    assert request["id"] == "different-target"
    assert "sources" not in request["derive"]
    assert request["derive"]["limits"] == {"source_calls": 0, "retained_bytes": 0}
    assert request["derive"]["inputs"][LAW] == binding
    objects = [file for file in (destination / "store" / "objects").rglob("*") if file.is_file()]
    assert len(objects) == 1
    assert objects[0].name == obj.name
    assert objects[0].read_bytes() == obj.read_bytes() == saved


def test_replay_verification_rejects_reported_forward(tmp_path):
    save(tmp_path / "research.json", {"derive": {}})
    save(tmp_path / "result.json", {})
    save(tmp_path / "archive.json", {})
    save(tmp_path / "attempts.json", {"steps": {"observation": {"n_forward": 1}}})
    with pytest.raises(ValueError, match="without a model forward"):
        verify(tmp_path)
