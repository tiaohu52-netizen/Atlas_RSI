from base64 import b64decode
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from atlas_runtime.archive_frames import products, read
from atlas_runtime.contract.generated import artifact_id, schema_id


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
FRAME_FILE = FIXTURES / "worker_stream_adapter.ndjson"


def _products(raw, name="stream.ndjson"):
    return products(Path(name), {"collection": "research", "file": name}, raw, {})


def _frame(value):
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def test_worker_bundle_replays_full_schema_key_unit_and_original_measurement():
    raw = FRAME_FILE.read_bytes()
    bundle, observation = _products(raw)
    assert (bundle["kind"], bundle["file"], bundle["collection"]) == ("frame", "stream.ndjson", "research")
    assert (bundle["line"], bundle["pointer"], bundle["schema"], bundle["key"], bundle["unit"]) == (
        1, "/bundle", schema_id("bundle"), "demo.value", "count")
    assert bundle["object"] == sha256(raw).hexdigest()
    body = read(raw, bundle)
    assert body == json.loads(raw.splitlines()[0])["bundle"]
    assert body["caliber"]["estimator"] == "fixture" and body["value"]["data_base64"] == "AQAAAAAAAAA="
    assert (observation["line"], observation["schema"], observation["port"], observation["key"]) == (
        4, "application/json", "value", "layer0")
    assert read(raw, observation)["value"] == 3.42


def test_done_and_typed_observe_export_a_declared_value_and_skip_failed_measurements():
    named = {"schema": "test.loss_panel/1", "key": "loss", "unit": "nats", "rows": [1, 2]}
    rows = [{"done": {"output": {"schema": "test.loss_panel/1", "value": named}, "n_forward": 0}},
            {"observe": {"node": "panel", "port": "v", "status": "observed", "unit": "nats", "value": named}},
            {"done": {"output": {"schema": "application/json", "value": named}, "n_forward": 0}},
            {"observe": {"node": "panel", "status": "missing", "unit": "nats", "reason": "no visit"}},
            {"observe": {"node": "panel", "progress": "dropped", "unit": "nats", "value": named}},
            {"observe": {"node": "panel", "status": "ok", "unit": "nats", "value": named, "version": "2"}}]
    raw = b"\n".join(map(_frame, rows))
    refs = _products(raw, "typed.jsonl")
    assert [(ref["line"], ref["pointer"], ref["schema"]) for ref in refs] == [
        (1, "/done/output/value", "test.loss_panel/1"), (2, "/observe/value", "test.loss_panel/1"),
        (3, "/done/output/value", "application/json"), (3, "/done/output/value", "test.loss_panel/1")]
    assert all(read(raw, ref) == named for ref in refs)
    assert [ref["key"] for ref in refs] == ["loss", "panel", "loss", "loss"]


def test_arbitrary_corpus_and_malformed_or_non_response_records_are_not_scientific_products():
    assert _products((FIXTURES / "ir_readout_rows.jsonl").read_bytes()) == []
    original = json.loads(FRAME_FILE.read_bytes().splitlines()[0])["bundle"]
    old = {**original, "schema": artifact_id("bundle", 1)}
    no_payload = {key: value for key, value in old.items() if key != "value"}
    wrong_width = {**original, "value": {**original["value"], "shape": [2]}}
    wrong_base64 = {**original, "value": {**original["value"], "data_base64": "nonsense??"}}
    faux = [{"id": "document", "schema": "test.document/1", "value": 2},
            {"bundle": {"schema": schema_id("bundle"), "key": "untyped", "unit": "token", "value": 4}},
            {"bundle": no_payload}, {"bundle": wrong_width}, {"bundle": wrong_base64},
            {"bundle": original, "doc_id": "nested"}, {"observation": {"node": "not a frame", "value": 4}},
            {"observe": {"node": "invalid sample", "value": 4, "unit": "count", "sample_count": -1}},
            {"done": {"output": {"schema": "missing value"}}}]
    raw = b"\n".join([*map(_frame, faux), b'{"observe":{},"observe":{"node":"x","unit":"u","value":1}}',
                      b'{"done":{"output":{"schema":"test.large/1","value":1e999}}}',
                      _frame({"bundle": old})])
    refs = _products(raw)
    assert len(refs) == 1 and refs[0]["line"] == len(faux) + 3
    assert read(raw, refs[0]) == old
    assert _products(raw, "ignored.json") == []


def test_file_digest_and_line_scope_prevent_stale_or_retargeted_replay():
    raw = FRAME_FILE.read_bytes()
    first, second = _products(raw)
    with pytest.raises(ValueError, match="file differs"):
        read(raw + b"\n", first)
    with pytest.raises(ValueError, match="line differs"):
        read(raw, {**first, "line": second["line"]})
    with pytest.raises(ValueError, match="line is absent"):
        read(raw, {**first, "line": 100})
    for key, value in (("schema", "test.wrong/1"), ("key", "another"), ("unit", "nats"),
                       ("pointer", "/bundle/value"), ("value_sha256", "0" * 64), ("frame", "done")):
        with pytest.raises(ValueError, match="product scope"):
            read(raw, {**first, key: value})


def test_utf8_bom_crlf_and_blank_lines_keep_physical_line_addresses():
    first = _frame({"observe": {"node": "值", "unit": "count", "value": 5}})
    last = _frame({"done": {"output": {"schema": "test.scalar/1", "value": 8}}})
    bom = b"\xef\xbb\xbf"
    raw = bom + first + b"\r\n\r\n" + last
    a, b = _products(raw)
    assert (a["line"], b["line"]) == (1, 3)
    assert a["line_sha256"] == sha256(bom + first).hexdigest()
    assert b["line_sha256"] == sha256(last).hexdigest()
    assert read(raw, a)["value"] == 5 and read(raw, b) == 8


def test_replayed_measure_frames_enter_existing_native_nll_formula(tmp_path):
    native = Path(os.environ.get("ATLAS_BIN", ""))
    if not native.is_file():
        pytest.skip("set ATLAS_BIN to an existing atlas executable")
    pytest.importorskip("torch")
    request = {"op": "measure", "model": "synth:dense", "rowset": "test", "input_ids": [1, 2, 3, 4], "eval_pos": [1],
               "plan": {"items": [{"quantity": "readout.nll", "pathway_id": "lm_head", "path": "head",
                                   "computes": "nll", "unit": "nll", "estimator": "measure.nll",
                                   "scope": "n/a", "status": "ready"}]}}
    root = FIXTURES.parent
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "TMP": str(tmp_path), "TEMP": str(tmp_path),
           "ATLAS_TMPDIR": str(tmp_path),
           "ATLAS_WORK": str(tmp_path / "work"), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    worker = subprocess.run([sys.executable, "-B", str(root / "python/atlas_worker.py"), "--device", "cpu"],
                            input=_frame(request) + b"\n", capture_output=True, timeout=60, cwd=root, env=env)
    assert worker.returncode == 0, worker.stderr.decode("utf-8", errors="replace")
    assert json.loads(worker.stdout.splitlines()[-1])["done"]["n_forward"] == 1

    bundles, inputs = {}, []
    for ref in _products(worker.stdout, "measurement.ndjson"):
        bundle = read(worker.stdout, ref)
        assert ref["schema"] == schema_id("bundle")
        reading = bundle["meta"]["reading"]
        bundles[reading] = bundle
        artifact = tmp_path / f"{reading}.json"
        payload = _frame(bundle)
        artifact.write_bytes(payload)
        inputs.append({"id": reading, "role": "readout", "meta": {"bundle_observation": {
            "path": artifact.name, "module": "lm_head", "bind": "tensor",
            "source_sha256": "sha256:" + sha256(payload).hexdigest()}}})
    assert {key: value["unit"] for key, value in bundles.items()} == {"logits": "scalar", "target": "index"}
    computation = {"schema": schema_id("computation"), "id": "archive.nll", "inputs": inputs,
                   "nodes": [{"id": "fold", "op": "atlas.nll_mean", "level": "l2",
                              "args": [{"port": key, "input": key} for key in ("logits", "target")],
                              "outputs": [{"name": "v", "identity": {"unit": "nll", "estimator": "atlas.nll_mean"}}]}],
                   "outputs": [{"id": "result", "node": "fold", "port": "v", "quantity": "readout.nll"}]}
    path, output = tmp_path / "computation.json", tmp_path / "result.json"
    path.write_bytes(_frame(computation))
    run = subprocess.run([str(native.resolve()), "compute", "run", str(path), "--out", str(output)],
                         capture_output=True, timeout=45, cwd=root, env=env)
    assert run.returncode == 0, (run.stdout, run.stderr)
    scores = [score for score, in struct.iter_unpack("<f", b64decode(bundles["logits"]["value"]["data_base64"]))]
    target, = struct.unpack("<q", b64decode(bundles["target"]["value"]["data_base64"]))
    peak = max(scores)
    independent = peak + math.log(math.fsum(math.exp(score - peak) for score in scores)) - scores[target]
    observed = json.loads(output.read_bytes())["outputs"][0]["value"]
    assert observed == pytest.approx(independent, abs=1e-12)
