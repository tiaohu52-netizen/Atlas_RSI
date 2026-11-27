"""Worker observation -> CLI comparison, including changed scope and samples."""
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
class MeasureComparisonE2E(unittest.TestCase):
    def test_same_and_different_observation_coverage(self):
        spec = importlib.util.spec_from_file_location("coverage_worker_e2e", ROOT / "python/atlas_worker.py")
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        args = types.SimpleNamespace(device="cpu", snapshot_id="test", rowset="", cut=0,
                                     n=1, rows="", template="", tokenizer="", seg_names="")
        runner = worker.Worker(args)
        plan = {"items": [{"quantity": "readout.nll", "pathway_id": "lm_head", "path": "head",
                           "computes": "nll", "unit": "nll", "estimator": "measure.nll",
                           "scope": "n/a", "status": "ready"}]}
        def observe(ids, pos, invocation=None):
            local_plan = json.loads(json.dumps(plan))
            if invocation is not None:
                local_plan["items"][0]["invocation"] = invocation
            req = {"op": "measure", "model": "synth:dense", "rowset": "test",
                   "input_ids": ids, "eval_pos": pos, "plan": local_plan}
            rows = runner.handle(req)
            errors = [r for r in rows if "error" in r]
            self.assertEqual(errors, [])
            return next(r["bundle"] for r in rows if "bundle" in r)
        base = observe([1, 2, 3, 4], [0])
        same = observe([1, 2, 3, 4], [0])
        position = observe([1, 2, 3, 4], [1])
        sample = observe([1, 2, 4, 5], [0])
        invocation = observe([1, 2, 3, 4], [0], 0)
        unknown = json.loads(json.dumps(base))
        del unknown["caliber"]["extra"]["samples_per_pathway"]
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for idx, value in enumerate((base, same, position, sample, unknown, invocation)):
                path = Path(temp) / (str(idx) + ".json")
                path.write_text(json.dumps(value), encoding="utf-8")
                paths.append(str(path))
            model_hash = base["provenance"]["model_hash"]
            witness = json.dumps({"model": model_hash})
            # worker 交的是 L1 张量（position × feature 两条轴），不是折好的标量。
            # 比较前把**每条轴**钉到一个标签，剩下恰好一个元素；这些用例测的是
            # 观测口径的可比性（位置 / 样本 / 调用 / 缺事实），钉到哪个元素不影响判据。
            pin = json.dumps({"position": 0, "feature": 0})
            def compare(other, varying=None):
                cmd = [str(BIN), "compute", "compare", paths[0], paths[other],
                       "--left-output", "lm_head", "--right-output", "lm_head",
                       "--left-select", pin, "--right-select", pin,
                       "--relation", "equal_within_tolerance", "--tolerance", "1e-6",
                       "--domain", "same observation", "--left-witness", witness,
                       "--right-witness", witness]
                if varying is not None:
                    cmd += ["--vary-context", json.dumps(varying)]
                proc = subprocess.run(cmd, text=True, capture_output=True, timeout=30)
                self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                return json.loads(proc.stdout)
            matching = compare(1)
            self.assertEqual(matching["relation_outcome"], "approximate_within_tolerance")
            # The path is unchanged, but its measured content and context change.
            Path(paths[1]).write_text(json.dumps(position), encoding="utf-8")
            changed = compare(1)
            self.assertNotEqual(changed["id"], matching["id"])
            self.assertEqual(changed["relation_outcome"], "incomparable")
            for idx, facet in ((2, "eval_pos"), (3, "samples"), (5, "invocation")):
                result = compare(idx)
                self.assertEqual(result["relation_outcome"], "incomparable")
                self.assertNotIn("difference", result)
                self.assertIn(facet, result["reason"])
            varied = compare(2, ["eval_pos"])
            self.assertEqual(varied["relation"]["meta"]["vary_context"], ["eval_pos"])
            self.assertIn(varied["relation_outcome"], ("approximate_within_tolerance", "equivalence_rejected"))
            self.assertIn("difference", varied)
            self.assertEqual(compare(3, ["eval_pos"])["relation_outcome"], "incomparable")
            self.assertEqual(compare(4, ["samples"])["relation_outcome"], "undetermined")
            missing = compare(4)
            self.assertEqual(missing["relation_outcome"], "undetermined")
            self.assertNotIn("difference", missing)
            self.assertIn("samples", missing["reason"])
