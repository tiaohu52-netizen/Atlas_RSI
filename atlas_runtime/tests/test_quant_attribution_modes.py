from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace

import pytest

from atlas_runtime.contract.generated import schema_id
from atlas_runtime.quant_attribution import arm_study, group_compare
from atlas_runtime.quant_attribution_contract import ARM_SCHEMA, COMPARISON_SCHEMA


ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ["ATLAS_WORK"]) if os.environ.get("ATLAS_WORK") else None


def reports():
    protocol = {"seed": "pair", "decode_steps": 2, "bootstrap_seed": 17, "bootstrap_draws": 50,
                "confidence": .95, "bound": {"max_mean_nll_delta": .02, "max_case_nll_delta": .04}}
    reference = {
        "schema": schema_id("loop_efficiency"), "action": "quant_deploy_arm", "arm": "bf16", "model": "parent",
        "baseline": {"digest": "parent"}, "protocol": protocol,
        "provenance": {"manifest_sha256": "panel", "device": "gpu", "capability": [8, 9], "torch_version": "v"},
        "resources": {"decoder_forwards": 6},
        "evidence": {"resident_bytes": 1_000, "operators": {}, "quantization": None, "rows": [
            {"id": name, "panel": "holdout", "group": "text", "nll_nats": 1., "decode_seconds": [.05, .05],
             "prefill_seconds": .09, "logits_sha256": "A"} for name in ("a", "b")]},
    }
    arm = deepcopy(reference)
    arm.update(arm="head", model="mixed", baseline={"digest": "mixed"})
    arm["evidence"].update(resident_bytes=800, quantization={"status": "active", "source_weight_digest": "parent"})
    for row, nll in zip(arm["evidence"]["rows"], (1.01, 1.02)):
        row.update(nll_nats=nll, decode_seconds=[.025, .025], prefill_seconds=.04, logits_sha256="B")
    return protocol, arm, reference


def test_modes_publish_a_distinct_consumer_and_legacy_envelopes(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "python"))
    from worker_op_quant_attribution import op_quant_attribution, operation_modes

    arm_mode, compare_mode = operation_modes["arm"], operation_modes["compare"]
    assert arm_mode["effect"] == "mutate" and arm_mode["ports"]["output"] == ARM_SCHEMA
    assert compare_mode["effect"] == "read" and compare_mode["ports"]["output"] == COMPARISON_SCHEMA
    assert compare_mode["ports"]["inputs"] == {name: {"schema": ARM_SCHEMA, "required": True}
                                                for name in ("arm_report", "reference_report")}
    protocol, arm, reference = reports()
    ref_path = tmp_path / "reference.json"
    raw = json.dumps(reference).encode("utf-8")
    ref_path.write_bytes(raw)
    request = {**compare_mode["request"], "protocol": protocol, "group": "head", "arm_report": arm,
               "reference_report": {"path": str(ref_path), "sha256": sha256(raw).hexdigest()}}
    cpu = SimpleNamespace(device="cpu")
    done = op_quant_attribution(cpu, request)[0]["done"]
    assert done["n_forward"] == 0 and done["n_rows"] == 2
    assert done["output"]["schema"] == COMPARISON_SCHEMA
    value = done["output"]["value"]
    assert value["resources"]["decoder_forwards"] == 12
    assert value["evidence"]["mean_nll_delta"] == pytest.approx(.015)
    assert value["evidence"]["speed"]["geometric_decode_speedup"] == pytest.approx(2.)
    assert value["selection"]["accepted"] is True
    assert value["evidence"]["deployment"]["realized_freed_bytes"] == 200
    with pytest.raises(ValueError, match="unsupported output_contract"):
        op_quant_attribution(cpu, {**request, "output_contract": ARM_SCHEMA})
    with pytest.raises(ValueError, match="unsupported output_contract"):
        op_quant_attribution(cpu, {**arm_mode["request"], "output_contract": COMPARISON_SCHEMA})
    request.pop("output_contract")
    assert op_quant_attribution(cpu, request)[0]["done"]["output"] == {
        "schema": schema_id("loop_efficiency"), "value": value}
    ref_path.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="digest differs"):
        op_quant_attribution(cpu, request)


def test_comparison_rejects_swaps_aliases_comparisons_and_mismatched_panels():
    protocol, arm, reference = reports()
    comparison = group_compare(protocol, arm, reference, "head")
    with pytest.raises(ValueError, match="measured arm reports"):
        group_compare(protocol, comparison, reference, "head")
    for candidate, control in ((arm, deepcopy(arm)), (reference, arm)):
        with pytest.raises(ValueError, match="distinct BF16 reference"):
            group_compare(protocol, candidate, control, "head")
    with pytest.raises(ValueError, match="named group arm"):
        group_compare(protocol, arm, reference, "unrelated")
    with pytest.raises(ValueError, match="measured decode_steps"):
        group_compare({**protocol, "decode_steps": 4}, arm, reference, "head")
    stale = deepcopy(reference)
    stale["provenance"]["manifest_sha256"] = "another"
    with pytest.raises(ValueError, match="manifest_sha256"):
        group_compare(protocol, arm, stale, "head")
    wrong_parent = deepcopy(reference)
    wrong_parent["baseline"]["digest"] = "different"
    with pytest.raises(ValueError, match="mounted expression and its BF16 parent"):
        group_compare(protocol, arm, wrong_parent, "head")
    moved_row = deepcopy(reference)
    moved_row["evidence"]["rows"][0]["panel"] = "other"
    with pytest.raises(ValueError, match="source stratum differs"):
        group_compare(protocol, arm, moved_row, "head")
    moved_row["evidence"]["rows"][1]["id"] = moved_row["evidence"]["rows"][0]["id"]
    with pytest.raises(ValueError, match="distinct paired observations"):
        group_compare(protocol, arm, moved_row, "head")


def test_failed_model_load_restores_the_checkpoint_declaration(tmp_path):
    def failed_load(_):
        assert not declaration.exists()
        raise RuntimeError("load failed")

    declaration = tmp_path / ".atlas-quantization.json"
    declaration.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="load failed"):
        arm_study(SimpleNamespace(load=failed_load), {"model": f"hf:{tmp_path}", "mount_patterns": ["head"]}, [], {})
    assert declaration.read_text(encoding="utf-8") == "{}"
    assert not declaration.with_suffix(".json.attribution").exists()


def test_actual_split_deployment_arms_compare_through_worker_transport(tmp_path):
    receipts = WORK / "loop-speed-20261121" if WORK else None
    pins = {"mixed": "ae56fecf9f86ce9cf3d891670a9bb1409779b23b41e9c5796c130ef28bae4a24",
            "bf16": "a21385cc44b55241abe069b0e8a82d656efafae4117c2afd83cdf54bf2bf56bc"}
    if receipts is None:
        pytest.skip("historical two-arm receipts are not supplied via ATLAS_WORK")
    files = {name: receipts / f"quant-deploy-split-{name}-report.json" for name in pins}
    missing = [p.name for p in files.values() if not p.is_file()]
    if missing:
        pytest.skip("historical two-arm receipts are not supplied via ATLAS_WORK: %s"
                    % ", ".join(missing))
    data = {name: f.read_bytes() for name, f in files.items()}
    assert {name: sha256(raw).hexdigest() for name, raw in data.items()} == pins
    mixed, bf16 = json.loads(data["mixed"]), json.loads(data["bf16"])
    request = {"op": "quant_attribution", "action": "quant_attribution_compare", "group": "mixed",
               "protocol": bf16["protocol"], "output_contract": COMPARISON_SCHEMA,
               "arm_report": {"path": str(files["mixed"]), "sha256": pins["mixed"]},
               "reference_report": {"path": str(files["bf16"]), "sha256": pins["bf16"]}}
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "TMP": str(tmp_path), "TEMP": str(tmp_path),
           "ATLAS_TMPDIR": str(tmp_path),
           "ATLAS_WORK": str(tmp_path / "work"), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    worker = subprocess.run([sys.executable, "-B", str(ROOT / "python/atlas_worker.py"), "--device", "cpu"],
                            input=(json.dumps(request) + "\n").encode("utf-8"), capture_output=True,
                            timeout=75, cwd=ROOT, env=env)
    assert worker.returncode == 0, (worker.stdout, worker.stderr)
    done = json.loads(worker.stdout.splitlines()[-1])["done"]
    assert done["n_forward"] == 0 and done["n_rows"] == 14
    assert done["output"]["schema"] == COMPARISON_SCHEMA
    value = done["output"]["value"]
    mixed_rows, bf16_rows = ({row["id"]: row for row in report["evidence"]["rows"]} for report in (mixed, bf16))
    deltas = [mixed_rows[name]["nll_nats"] - bf16_rows[name]["nll_nats"] for name in mixed_rows]
    speed = [sum(bf16_rows[name]["decode_seconds"]) / sum(mixed_rows[name]["decode_seconds"]) for name in mixed_rows]
    assert value["evidence"]["mean_nll_delta"] == pytest.approx(statistics.mean(deltas), abs=1e-14)
    assert value["evidence"]["max_case_nll_delta"] == max(deltas)
    assert value["evidence"]["speed"]["geometric_decode_speedup"] == pytest.approx(math.prod(speed) ** (1 / len(speed)))
    assert value["evidence"]["deployment"]["realized_freed_bytes"] == 2_631_432_192
    assert value["resources"]["decoder_forwards"] == 812
    assert value["selection"]["accepted"] is False
