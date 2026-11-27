"""A real worker bundle travels through compute, dispatch and comparison."""
import base64
import struct
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("ATLAS_BIN", ROOT / "target/debug/atlas"))
try:
    import torch  # noqa: F401
except Exception:
    torch = None


@unittest.skipIf(torch is None or not BIN.is_file(), "requires torch and the atlas binary")
class MeasurementGraphLineage(unittest.TestCase):
    def test_worker_bundle_to_graph_and_comparison(self):
        spec = importlib.util.spec_from_file_location("lineage_worker", ROOT / "python/atlas_worker.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = types.SimpleNamespace(device="cpu", snapshot_id="test", rowset="", cut=0,
                                     n=1, rows="", template="", tokenizer="", seg_names="")
        runner = module.Worker(args)
        plan = {"items": [{"quantity":"readout.nll", "pathway_id":"lm_head", "path":"head",
                           "computes":"nll", "unit":"nll", "estimator":"measure.nll",
                           "scope":"n/a", "status":"ready"}]}
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            results = []
            for position in (0, 1):
                request = {"op":"measure", "model":"synth:dense", "rowset":"test",
                           "input_ids":[1,2,3,4], "eval_pos":[position], "plan":plan}
                records = runner.handle(request)
                self.assertFalse([v for v in records if "error" in v], records)
                bundle = next(v["bundle"] for v in records if "bundle" in v)
                (temp / f"bundle{position}.json").write_text(json.dumps(bundle), encoding="utf-8")
                computation = {
                    "schema":"atlas.computation/2", "id":f"observation-{position}",
                    "inputs":[{"id":"x", "role":"artifact", "meta":{"bundle_observation":{
                        "path":f"bundle{position}.json", "module":"lm_head",
                        "select":{"position":0,"feature":0}, "model_witness":"fixture:synth"}}}],
                    "nodes":[{"id":"n", "op":"atlas.affine", "level":"l2",
                              "args":[{"port":"x", "input":"x"}], "params":{"a":2,"b":0},
                              # 单位跟着操作数走：钉出来的那个 L1 元素是 scalar，不是 nll。
                              "outputs":[{"name":"v", "identity":{"unit":"scalar", "estimator":"measure.nll"}}]}],
                    "outputs":[{"id":"out", "node":"n", "port":"v", "quantity":"twice_reading"}]
                }
                cpath = temp / f"computation{position}.json"
                cpath.write_text(json.dumps(computation), encoding="utf-8")
                result = temp / f"result{position}.json"
                dispatch = temp / f"dispatch{position}.json"
                proc = subprocess.run([str(BIN),"compute","run",str(cpath),"--out",str(result),
                                       "--dispatch-out",str(dispatch)], text=True, capture_output=True)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                data = json.loads(result.read_text())
                raw = base64.b64decode(bundle["value"]["data_base64"])
                # 钉住的元素是 axis_of_dim=["position","feature"] 都取 0 的那个 f32。
                expected = struct.unpack("<f", raw[:4])[0] * 2
                self.assertAlmostEqual(data["outputs"][0]["value"], expected, places=10)
                ctx = data["outputs"][0]["meta"]["measurement_context"]
                self.assertEqual(ctx["eval_pos"]["positions"], [position])
                lineage = data["outputs"][0]["meta"]["measurement_context_lineage"]
                self.assertTrue(lineage["source_provenance"]["input:x"]["sha256"].startswith("sha256:"))
                packet = json.loads(dispatch.read_text())
                self.assertEqual(packet["resolved"]["n"]["v"]["meta"]["measurement_context"]["eval_pos"]["positions"], [position])
                results.append(str(result))
            # Inconsistent inline value and claimed digest are rejected before arithmetic.
            broken = json.loads((temp / "computation0.json").read_text())
            broken["inputs"][0]["value"] = -999
            bad_path = temp / "bad.json"
            bad_path.write_text(json.dumps(broken))
            proc = subprocess.run([str(BIN),"compute","run",str(bad_path)], text=True, capture_output=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("冲突", proc.stdout + proc.stderr)
            broken["inputs"][0].pop("value")
            broken["inputs"][0]["meta"]["bundle_observation"]["source_sha256"] = "sha256:wrong"
            bad_path.write_text(json.dumps(broken))
            proc = subprocess.run([str(BIN),"compute","run",str(bad_path)], text=True, capture_output=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("摘要不匹配", proc.stdout + proc.stderr)
            # Without an explicit model witness, even identical values cannot
            # establish the model source identity.
            unwitnessed = json.loads((temp / "computation0.json").read_text())
            del unwitnessed["inputs"][0]["meta"]["bundle_observation"]["model_witness"]
            bad_path.write_text(json.dumps(unwitnessed))
            unwitnessed_result = temp / "unwitnessed.json"
            proc = subprocess.run([str(BIN),"compute","run",str(bad_path),"--out",str(unwitnessed_result)],
                                  text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            unknown_cmd = [str(BIN),"compute","compare",str(unwitnessed_result),str(unwitnessed_result),
                           "--left-output","out","--right-output","out","--relation","equal_within_tolerance",
                           "--tolerance","0.1","--domain","identity unknown"]
            proc = subprocess.run(unknown_cmd, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["relation_outcome"], "undetermined")
            cmd = [str(BIN),"compute","compare",results[0],results[1],"--left-output","out",
                   "--right-output","out","--relation","equal_within_tolerance", "--tolerance","0.1",
                   "--domain","different positions"]
            proc = subprocess.run(cmd, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            result = json.loads(proc.stdout)
            self.assertEqual(result["relation_outcome"], "incomparable")
            self.assertIn("eval_pos", result["reason"])
            self.assertNotIn("difference", result)
            proc = subprocess.run(cmd + ["--vary-context", '["eval_pos"]'], text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            varied = json.loads(proc.stdout)
            self.assertIn(varied["relation_outcome"], ("approximate_within_tolerance", "equivalence_rejected"))
            self.assertIn("difference", varied)
