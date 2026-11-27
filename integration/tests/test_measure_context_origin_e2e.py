"""Result-path observation identity: witness-grade contexts compare, hand-filled ones do not."""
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
class ResultContextOriginE2E(unittest.TestCase):
    """A real worker bundle travels into a computation result; the result's
    observation context is only a witness when its lineage points back at the
    bundle. A hand-filled `measurement_context` never is."""

    def worker(self):
        spec = importlib.util.spec_from_file_location("origin_worker", ROOT / "python/atlas_worker.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = types.SimpleNamespace(device="cpu", snapshot_id="test", rowset="", cut=0,
                                     n=1, rows="", template="", tokenizer="", seg_names="")
        return module.Worker(args)

    def measure_bundle(self, runner, ids, position):
        plan = {"items": [{"quantity": "readout.nll", "pathway_id": "lm_head", "path": "head",
                           "computes": "nll", "unit": "nll", "estimator": "measure.nll",
                           "scope": "n/a", "status": "ready"}]}
        request = {"op": "measure", "model": "synth:dense", "rowset": "test",
                   "input_ids": ids, "eval_pos": position, "plan": plan}
        rows = runner.handle(request)
        self.assertEqual([r for r in rows if "error" in r], [], rows)
        return next(r["bundle"] for r in rows if "bundle" in r)

    def result_from_bundle(self, temp, name, bundle):
        path = Path(temp) / (name + ".json")
        path.write_text(json.dumps(bundle), encoding="utf-8")
        computation = {
            "schema": "atlas.computation/2", "id": "observation." + name,
            "inputs": [{"id": "x", "role": "artifact", "meta": {"bundle_observation": {
                "path": str(path), "module": "lm_head",
                # L1 读数是 position x feature 两条轴；把每条轴钉住才剩下一个元素。
                "select": {"position": 0, "feature": 0},
                "model_witness": "sha256:weights:fixture"}}}],
            "nodes": [{"id": "n", "op": "atlas.affine", "level": "l2",
                       "args": [{"port": "x", "input": "x"}], "params": {"a": 2, "b": 0},
                       # 单位跟着操作数走：钉出来的那个 L1 元素是 scalar，不是 nll。
                       "outputs": [{"name": "v", "identity": {"unit": "scalar",
                                                              "estimator": "measure.nll"}}]}],
            "outputs": [{"id": "out", "node": "n", "port": "v", "quantity": "twice_reading"}],
        }
        cpath = Path(temp) / (name + ".computation.json")
        cpath.write_text(json.dumps(computation), encoding="utf-8")
        result = Path(temp) / (name + ".result.json")
        proc = subprocess.run([str(BIN), "compute", "run", str(cpath), "--out", str(result)],
                              text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return result

    def compare(self, left, right, extra=()):
        cmd = [str(BIN), "compute", "compare", str(left), str(right),
               "--left-output", "out", "--right-output", "out",
               "--relation", "equal_within_tolerance", "--tolerance", "1e-9",
               "--domain", "same observation"]
        cmd.extend(extra)
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return json.loads(proc.stdout)

    def test_witnessed_results_compare_and_declared_ones_do_not(self):
        runner = self.worker()
        with tempfile.TemporaryDirectory() as temp:
            pos0 = self.measure_bundle(runner, [1, 2, 3, 4], [0])
            pos1 = self.measure_bundle(runner, [1, 2, 3, 4], [1])
            left = self.result_from_bundle(temp, "left", pos0)
            right = self.result_from_bundle(temp, "right", pos0)
            other = self.result_from_bundle(temp, "other", pos1)

            # 身份完整（同一 bundle 观测、lineage 指回来源）⇒ 可以比较。
            same = self.compare(left, right)
            self.assertEqual(same["relation_outcome"], "approximate_within_tolerance")
            self.assertEqual(same["difference"], 0.0)
            self.assertEqual(same["left"]["context_origin"], "witness")
            self.assertEqual(same["right"]["context_origin"], "witness")

            # eval_pos 不同 ⇒ 拒绝比较，且理由点名缺/冲突的字段，不带差值。
            moved = self.compare(left, other)
            self.assertEqual(moved["relation_outcome"], "incomparable")
            self.assertNotIn("difference", moved)
            self.assertIn("eval_pos", moved["reason"])
            varied = self.compare(left, other, ["--vary-context", '["eval_pos"]'])
            self.assertIn(varied["relation_outcome"],
                          ("approximate_within_tolerance", "equivalence_rejected"))
            self.assertIn("difference", varied)

            # 手填 measurement_context：把见证那一侧的口径原样抄过来、只抹掉
            # lineage —— 写得一模一样也不算见证。
            filled = json.loads(left.read_text())["outputs"][0]["meta"]["measurement_context"]
            declared = []
            for name, source in (("dleft", left), ("dright", right)):
                data = json.loads(source.read_text())
                data["outputs"][0]["meta"]["measurement_context"] = filled
                data["outputs"][0]["meta"].pop("measurement_context_lineage", None)
                path = Path(temp) / (name + ".json")
                path.write_text(json.dumps(data), encoding="utf-8")
                declared.append(path)
            hand = self.compare(declared[0], declared[1])
            self.assertEqual(hand["relation_outcome"], "undetermined")
            self.assertNotIn("difference", hand)
            self.assertIn("不是上游见证", hand["reason"])
            self.assertEqual(hand["left"]["context_origin"], "declared")
            self.assertEqual(hand["right"]["context_origin"], "declared")

            # 一侧见证、一侧手填：见证那一侧也不能替声明那一侧作证。
            mixed = self.compare(left, declared[1])
            self.assertEqual(mixed["relation_outcome"], "undetermined")
            self.assertNotIn("difference", mixed)
            self.assertEqual(mixed["left"]["context_origin"], "witness")
            self.assertEqual(mixed["right"]["context_origin"], "declared")

            # 手填口径与见证口径冲突时仍然不可比，且点名冲突的字段。
            conflicting = json.loads(declared[1].read_text())
            conflicting["outputs"][0]["meta"]["measurement_context"]["eval_pos"] = {
                "selection": "explicit", "positions": [1]}
            cpath = Path(temp) / "conflicting.json"
            cpath.write_text(json.dumps(conflicting), encoding="utf-8")
            clash = self.compare(left, cpath)
            self.assertEqual(clash["relation_outcome"], "incomparable")
            self.assertNotIn("difference", clash)
            self.assertIn("eval_pos", clash["reason"])
