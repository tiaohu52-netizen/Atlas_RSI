"""L1 读数进 Rust：Python 只交张量，NLL 的折叠由分发生成公式 `atlas.nll_mean` 做。

这条链是设计 §3.2 PY-1 的正解：执行器不在 Python 里算熵 / NLL / 均值（那是 L2），
而比较层要的是一个数 —— 数必须由 Rust 在类型化计算图上从 L1 张量折出来。
这里核对的正是**折叠本身**：同一份 bundle 字节，Rust 的结果与 numpy 独立参照一致。
"""
import base64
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
    import numpy as np
    import torch  # noqa: F401  (worker 的前向需要 torch)
except Exception:
    np = None
    torch = None

WITNESS = json.dumps({"model": "sha256:weights:fixture"})

PLAN = {"items": [{"quantity": "readout.nll", "pathway_id": "lm_head", "path": "head",
                   "computes": "nll", "unit": "nll", "estimator": "measure.nll",
                   "scope": "n/a", "status": "ready"}]}


@unittest.skipIf(torch is None or np is None or not BIN.is_file(),
                 "requires torch, numpy and the atlas binary")
class MeasureFoldInRust(unittest.TestCase):
    def worker(self):
        spec = importlib.util.spec_from_file_location("fold_worker", ROOT / "python/atlas_worker.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = types.SimpleNamespace(device="cpu", snapshot_id="test", rowset="", cut=0,
                                     n=1, rows="", template="", tokenizer="", seg_names="")
        return module.Worker(args)

    def readings(self, runner, temp, position):
        """op=measure ⇒ 把这个位置的 L1 读数原样落盘（不重算、不改写）。"""
        rows = runner.handle({"op": "measure", "model": "synth:dense", "rowset": "test",
                              "input_ids": [1, 2, 3, 4], "eval_pos": [position], "plan": PLAN})
        self.assertEqual([v for v in rows if "error" in v], [], rows)
        bundles = {v["bundle"]["meta"]["reading"]: v["bundle"] for v in rows if "bundle" in v}
        self.assertEqual(sorted(bundles), ["logits", "target"], sorted(bundles))
        paths = {}
        for name, bundle in bundles.items():
            # 单位是类型检查的输入：logits 是 scalar，target 是词表下标 index。
            self.assertEqual(bundle["unit"], "scalar" if name == "logits" else "index", bundle["key"])
            self.assertTrue(bundle["axis_of_dim"], "秩 ≥ 2 的读数必须声明每一维是哪条轴")
            path = Path(temp) / ("pos%d.%s.json" % (position, name))
            path.write_text(json.dumps(bundle), encoding="utf-8")
            paths[name] = (path, bundle)
        return paths

    def fold(self, temp, paths, name):
        computation = {
            "schema": "atlas.computation/2", "id": "fold.pos%d" % name,
            "objects": [{"id": "M", "kind": "model",
                         "identity": {"architecture": "unspecified"}, "visibility": "white"}],
            "inputs": [
                {"id": "logits", "role": "readout", "meta": {"bundle_observation": {
                    "path": paths["logits"][0].name, "module": "lm_head", "bind": "tensor",
                    "model_witness": "sha256:weights:fixture"}}},
                {"id": "target", "role": "readout", "meta": {"bundle_observation": {
                    "path": paths["target"][0].name, "module": "lm_head", "bind": "tensor",
                    "model_witness": "sha256:weights:fixture"}}},
            ],
            # 折叠住在公式里：crates/atlas-formula/formulas/model_math.atlas 的 nll_mean。
            "nodes": [{"id": "fold", "op": "atlas.nll_mean", "level": "l2",
                       "args": [{"port": "logits", "input": "logits"},
                                {"port": "target", "input": "target"}],
                       # 单位取自公式声明：`nll_mean -> nll`（无量纲体打具名标签）。
                       # 写成 scalar 会被 `graph.unit_equality` 拒 —— 这条测试就是那条闸的证据。
                       "outputs": [{"name": "v", "identity": {"unit": "nll",
                                                              "estimator": "atlas.nll_mean",
                                                              "model": "M"}}]}],
            "outputs": [{"id": "out", "node": "fold", "port": "v", "quantity": "readout.nll"}],
        }
        cpath = Path(temp) / ("fold%s.computation.json" % name)
        cpath.write_text(json.dumps(computation), encoding="utf-8")
        result = Path(temp) / ("fold%s.result.json" % name)
        proc = subprocess.run([str(BIN), "compute", "run", str(cpath), "--out", str(result)],
                              text=True, capture_output=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return result, cpath

    def numpy_nll(self, logits_bundle, target_bundle):
        """独立参照：直接从 bundle 的字节按定义算（float64，不走 Rust 的那条实现）。"""
        logits = np.frombuffer(base64.b64decode(logits_bundle["value"]["data_base64"]),
                               dtype="<f4").astype(np.float64)
        shape = logits_bundle["value"]["shape"]
        logits = logits.reshape(shape)
        targets = np.frombuffer(base64.b64decode(target_bundle["value"]["data_base64"]),
                                dtype="<i8").reshape(target_bundle["value"]["shape"])
        shifted = logits - logits.max(axis=-1, keepdims=True)
        log_partition = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
        log_probs = shifted - log_partition
        picked = np.take_along_axis(log_probs, targets[..., None].astype(np.intp), axis=-1)[..., 0]
        return float(-picked.mean())

    def check(self, path):
        proc = subprocess.run([str(BIN), "check", str(path), "--json"],
                              text=True, capture_output=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return json.loads(proc.stdout)

    def test_rust_folds_the_python_l1_reading_and_the_two_agree(self):
        runner = self.worker()
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            paths0 = self.readings(runner, temp, 0)
            result0, _ = self.fold(temp, paths0, 0)
            data = json.loads(result0.read_text(encoding="utf-8"))
            got = float(data["outputs"][0]["value"])
            expected = self.numpy_nll(paths0["logits"][1], paths0["target"][1])
            self.assertLessEqual(abs(got - expected), 1e-9 * max(1.0, abs(expected)),
                                 "Rust 折叠与 numpy 独立参照必须一致：%r vs %r" % (got, expected))
            self.assertEqual(data["outputs"][0]["unit"], "nll",
                             "结果回执里的单位必须是公式声明的产出单位（nll_mean -> nll）")
            self.assertEqual(data["outputs"][0]["estimator"], "atlas.nll_mean")
            # 结果可回放：derivation 里点名公式与两个输入的原样载荷。
            method = json.loads(data["outputs"][0]["derivation"]["method"])[0]
            self.assertEqual(method, "atlas.nll_mean")
            self.assertEqual(self.check(result0)["ok"], True)
            # 口径由 bundle 见证进结果：位置、样本、调用、逐轴绑定都在。
            context = data["outputs"][0]["meta"]["measurement_context"]
            self.assertEqual(context["eval_pos"]["positions"], [0])
            self.assertEqual(context["samples"][0]["token_sha256"],
                             paths0["logits"][1]["caliber"]["extra"]["samples_per_pathway"]["lm_head"][0]["token_sha256"])
            self.assertEqual(context["invocation"], {"selection": "unique"})
            self.assertEqual(context["aggregation"], "none")

            paths1 = self.readings(runner, temp, 1)
            result1, _ = self.fold(temp, paths1, 1)

            def compare(left, right, extra=()):
                cmd = [str(BIN), "compute", "compare", str(left), str(right),
                       "--left-output", "out", "--right-output", "out",
                       "--relation", "equal_within_tolerance", "--tolerance", "0.1",
                       "--domain", "同一模型同一条输入，只有评测位置不同",
                       # 计算包里的 `model: "M"` 是包内引用：跨产物同名不等于同一个对象，
                       # 模型身份必须由调用方逐侧给出独立见证（协议 §1.4）。
                       "--left-witness", WITNESS, "--right-witness", WITNESS]
                cmd.extend(extra)
                proc = subprocess.run(cmd, text=True, capture_output=True, timeout=60)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                return json.loads(proc.stdout)

            strict = compare(result0, result1)
            self.assertEqual(strict["relation_outcome"], "incomparable")
            self.assertNotIn("difference", strict)
            self.assertIn("eval_pos", strict["reason"])
            contrast = compare(result0, result1, ["--vary-context", '["eval_pos"]'])
            self.assertIn(contrast["relation_outcome"],
                          ("approximate_within_tolerance", "equivalence_rejected"))
            self.assertIn("difference", contrast)
            self.assertEqual(contrast["left"]["context_origin"], "witness")
            other = float(json.loads((temp / "fold1.result.json").read_text(encoding="utf-8"))
                          ["outputs"][0]["value"])
            self.assertAlmostEqual(abs(float(contrast["difference"])), abs(got - other), places=9)

    def test_whole_reading_binding_must_be_declared_not_guessed(self):
        runner = self.worker()
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            paths = self.readings(runner, temp, 0)
            _, cpath = self.fold(temp, paths, 0)
            doc = json.loads(cpath.read_text(encoding="utf-8"))

            def run(mutation):
                broken = json.loads(json.dumps(doc))
                mutation(broken["inputs"][0]["meta"]["bundle_observation"])
                bad = Path(temp) / "bad.json"
                bad.write_text(json.dumps(broken), encoding="utf-8")
                proc = subprocess.run([str(BIN), "compute", "run", str(bad)],
                                      text=True, capture_output=True, timeout=60)
                self.assertNotEqual(proc.returncode, 0)
                return proc.stdout + proc.stderr

            # 整份读数不能再钉位取元素：两种绑定同时给就是用错。
            text = run(lambda obs: obs.update({"select": {"position": 0, "feature": 0}}))
            self.assertIn("bind=tensor 与 select", text)
            # 绑定方式不是开放串：不认识的就拒，不退化成「按默认走」。
            text = run(lambda obs: obs.update({"bind": "vector"}))
            self.assertIn("只认 scalar 或 tensor", text)


if __name__ == "__main__":
    unittest.main()
