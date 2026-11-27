"""A source Worker reuses the native host's already-open session on its locked boundary."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_attention_read_from_native_live_preserves_the_existing_prediction(tmp_path, monkeypatch):
    binary = Path(os.environ.get("ATLAS_BIN", ""))
    checkpoint = Path(os.environ.get("ATLAS_LIVE_ATTENTION_MODEL", ""))
    if not binary.is_file() or not checkpoint.is_dir():
        pytest.skip("requires ATLAS_BIN and ATLAS_LIVE_ATTENTION_MODEL pointing to a local checkpoint")
    monkeypatch.syspath_prepend(str(ROOT / "python"))
    from atlas_runtime.derivation_program import catalog_operations
    from atlas_runtime.goal_schedule import compile_goal
    from worker_protocol import operation_index
    env = {**os.environ, "ATLAS_ROOT": str(ROOT), "ATLAS_WORK": str(tmp_path), "ATLAS_STORE": str(tmp_path / "store"),
           "ATLAS_PYTHON": sys.executable, "ATLAS_WORKER": str(ROOT / "python/atlas_worker.py"), "ATLAS_BIN": str(binary),
           "TMP": str(tmp_path), "TEMP": str(tmp_path), "ATLAS_TMPDIR": str(tmp_path), "PYTHONUTF8": "1",
           "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def request(args, value):
        run = subprocess.run(args, input=json.dumps(value) + "\n", capture_output=True, text=True, encoding="utf8",
                             env=env, cwd=ROOT, timeout=180)
        if run.returncode:
            raise RuntimeError(run.stderr)
        return json.loads(run.stdout)

    def live(action, **fields):
        return request([str(binary), "agent", "live", "-", "--json"], {"action": action, **fields})

    def worker(operation, **fields):
        return request([sys.executable, "-B", str(ROOT / "python/atlas_worker.py"), "--device", "cpu"],
                       {"op": operation, **fields})

    with (tmp_path / "workspace.stderr").open("w+", encoding="utf8") as log:
        host = subprocess.Popen([str(binary), "workspace", "--headless", "--port", "0"], cwd=ROOT,
                                env=env, text=True, encoding="utf8", stdout=subprocess.PIPE, stderr=log,
                                stdin=subprocess.PIPE)
        session = None
        try:
            assert host.stdout.readline().strip().startswith("http://127.0.0.1:")
            opened = live("open", model=str(checkpoint), input_ids=[40, 6423, 4442], device="cpu")
            session = opened["session"]
            live("step", session=session, expected_revision=0, expected_position=0, reference_token=311)
            before = live("peek", session=session, expected_revision=0, expected_position=1, hash_logits=True)
            plan = compile_goal({"id": "resident-attention", "goal": "注意力缓存误差上界", "budget": 5},
                                catalog_operations([], set(), operation_index(discovery=True)), tmp_path, ROOT,
                                task_root=tmp_path / "agent", host_sessions=[session])
            assert [step["request"]["op"] for step in plan["program"]["steps"]] == [
                "live_attention_observe", "attention_cache_bound", "attention_cache_bound_summary", "derive_results"]
            source_request = plan["program"]["steps"][0]["request"]
            assert source_request["session"] == session and Path(source_request["session_root"]) == tmp_path / "agent"
            fields = {"session": session, "session_root": str(tmp_path / "agent"), "calls": [0]}
            stale = worker("live_attention_observe", **fields, version=0, position=0)
            assert "error" in stale
            source = worker("live_attention_observe", **fields, version="1")["done"]
            report = source["output"]["value"]
            assert report["status"] == "observed" and report["native_host"]["status_reads"] == 1
            assert report["resident_replay"]["input_ids"] == [40, 6423, 4442, 311]
            assert report["subject"]["session"] == session and report["subject"]["position"] == 1
            assert report["subject"]["boundary"] == 0 and report["subject"]["revision"].startswith("sha256:")
            bound = worker("attention_cache_bound", attention=report)["done"]
            summary = worker("attention_cache_bound_summary", bound=bound["output"]["value"])["done"]
            assert [frame["n_forward"] for frame in (source, bound, summary)] == [1, 0, 0]
            assert summary["output"]["value"]["subject"] == report["subject"]
            assert summary["output"]["value"]["defined_rows"] > 0
            after = live("peek", session=session, expected_revision=0, expected_position=1, hash_logits=True)
            for key in ("tokens", "position", "revision", "readout_revision", "weight_chain", "full_logits_sha256"):
                assert before[key] == after[key]
            assert after["prediction_reused"] is True
            live("close", session=session, expected_revision=0, expected_position=1)
            session = None
        finally:
            if session is not None:
                try:
                    status = live("status", session=session)
                    live("close", session=session, expected_revision=status["revision"], expected_position=status["position"])
                except RuntimeError:
                    pass
            if host.poll() is None:
                host.terminate()
            host.wait(timeout=20)
            host.stdin.close()
            host.stdout.close()
