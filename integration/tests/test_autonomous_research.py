"""Exercise model-only research, persistent results and specimen reload through the native CLI."""

import json
import os
from pathlib import Path
import subprocess
import time

import pytest


ROOT = Path(__file__).resolve().parents[2]
ATLAS = Path(os.environ.get("ATLAS_BIN") or ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas"))


@pytest.mark.skipif(not ATLAS.is_file(), reason="requires native Atlas CLI")
def test_native_agent_finds_a_hidden_effect_and_reloads_its_specimen(tmp_path):
    from examples.autonomous_models import emit

    emit(tmp_path / "models")
    task_root = tmp_path / "agent"
    env = dict(os.environ, ATLAS_ROOT=str(ROOT), ATLAS_WORK=str(tmp_path / "work"))
    def cli(*args):
        output = subprocess.run([str(ATLAS), "agent", *map(str, args), "--root", str(task_root), "--json"],
                                cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf8", timeout=120)
        assert output.returncode == 0, output.stderr
        return json.loads(output.stdout)
    def run(target, name):
        cli("research", "--model", target, "--id", name, "--trials", "24", "--device", "cpu")
        end = time.monotonic() + 120
        while time.monotonic() < end:
            state = cli("show", name)
            attempts = state["steps"][0]["attempts"]
            if attempts and attempts[-1].get("ended_ms"):
                assert attempts[-1]["status"] == "ready", attempts[-1].get("error")
                result = cli("result", name, "explore", "--value")
                return result.get("value", result)
            time.sleep(.3)
        pytest.fail("native model-only research did not finish")
    source = run(tmp_path / "models" / "interior.artifact", "unknown")
    assert source["access"]["adapter"] == "torchscript"
    assert source["model_forward_calls"] <= 24 and source["replay"]["consistent"]
    report = source["experiment"]
    assert all(row["observed"] == [0.] for row in report["trials"])
    assert report["interior_trials"][0]["observed"] == [1.] and report["audit"]["within_tolerance"]
    reloaded = run(source["specimen_path"], "surrogate")
    assert reloaded["observation_target"] == "fitted_specimen" and reloaded["replay"]["consistent"]
    assert Path(reloaded["specimen_path"]).resolve().is_relative_to(task_root)
