"""op=measure（零探针测量）的接线回归测试：stdlib、无 torch / NumPy 实体。

真实 worker 会被加载；只有「模型装载」和「通用执行器」换成小替身。
NDJSON 进程级用例只覆盖不碰模型的路径（必填校验 / 未知 op）。

**契约（设计 §3.2 PY-1 之后）**：``op=measure`` 交的是执行器**读到的张量**
（``measure.<量>.<读数>``，逐行一条，聚合口径 ``none``）；原来那条
``measure.<量>`` 是 Python 侧 ``mean_over_rows`` 折叠出来的 L2 ⇒ 已退役。
rms / 熵 / 有效秩这些量的定义与求值在 IR 文档上（``ir/probe_measure_estimators.json``）。
"""
from __future__ import annotations

import array
import base64
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
WORKER_PATH = ROOT / "python" / "atlas_worker.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_worker():
    spec = importlib.util.spec_from_file_location("atlas_worker_measure_test", WORKER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_torch():
    """只提供 worker 用到的属性：long / tensor，以及 **CUDA 计数器探测**。

    ``worker_receipts.ExecutionCost.peak_memory_bytes`` 会问
    ``torch.cuda.is_available()``：真 torch 上永远有这一项（CPU 机器返回 False），
    替身必须照同一个面给出，否则「收据里的显存峰值」这条义务在测试里就走不到。
    返回 False ⇒ ``peak_alloc_gib`` 是 None（没有计数器就不补 0，PY-6）。
    """
    torch = types.ModuleType("torch")
    torch.long = "long"
    torch.tensor = lambda values, dtype=None: types.SimpleNamespace(values=values, dtype=dtype)
    cuda = types.ModuleType("torch.cuda")
    cuda.is_available = lambda: False
    cuda.max_memory_allocated = lambda: 0
    torch.cuda = cuda
    return torch


def fake_measure(values=None, missing=None):
    """替身执行器：记录入参，返回固定读数 / 缺失清单。

    返回值形状是执行器自己的契约（``atlas_runtime/measure.py:run_plan``）：
    ``{quantity: {pathway_id: {"readings": {读数名: 张量}, ...}}}`` —— **张量原样**，
    不在这里算 rms / 熵 / 秩（那些是 L2，归 IR 文档）。
    """
    module = types.ModuleType("atlas_runtime.measure")
    module.calls = []
    # 真实执行器声明的数值 dtype（atlas_runtime.measure.EXECUTOR_VALUE_DTYPE）；
    # 口径记录必须来自执行器自己的声明，替身也要照这个契约来。
    module.EXECUTOR_VALUE_DTYPE = "float32"

    def reading(payload, computes="rms_norm"):
        return {"readings": {"activations": payload}, "level": "l1", "computes": computes,
                "read": "activations", "ir_formula": "mean(norm(x, feature) .* norm(x, feature))",
                "needs_formula": ""}

    def run_plan(model, ids, plan, eval_pos=None):
        module.calls.append({"ids": ids, "plan": list(plan)})
        if values is None:
            # 两条通路各交自己那份**原始激活**（[位置, 特征]）：位置和通路都刻意给
            # 不同的值 ⇒ 任何「跨行/跨通路折叠成一个均值」都会在这里露出来。
            return {"rms_norm": {"model.layers.10": reading(_arr([[1.0, 2.0, 3.0],
                                                                 [4.0, 5.0, 6.0],
                                                                 [7.0, 8.0, 9.0]])),
                                 "model.layers.2": reading(_arr([[1.0, 1.0, 1.0],
                                                                 [2.0, 2.0, 2.0],
                                                                 [3.0, 3.0, 3.0]]))}}, []
        return dict(values), list(missing or [])

    module.run_plan = run_plan
    module.reading = reading
    return module


def _arr(rows):
    """执行器交出的张量形状（numpy 只在替身里用来造形状，不进 worker 的算术）。"""
    import numpy as np

    return np.asarray(rows, dtype=np.float32)


def wire_values(bundle):
    """按协议的小端编码解回**带形状**的数组（不依赖 worker 的内部捷径）。"""
    ref = bundle["value"]
    raw = base64.b64decode(ref["data_base64"])
    code = {"i64": "q", "f64": "d", "f32": "f"}[ref["dtype"]]
    flat = list(array.array(code, raw))
    shape = list(ref["shape"])
    if len(shape) <= 1:
        return flat
    if len(shape) == 2:
        d0, d1 = shape
        return [[flat[i * d1 + j] for j in range(d1)] for i in range(d0)]
    raise AssertionError("用例没预料到的形状 %r" % (shape,))


_MISSING = object()


@contextlib.contextmanager
def faked_executor(executor):
    """把通用执行器换成替身，**两条查找路都堵住**（torch 也一样）。

    ``op_measure`` 取执行器的方式是 ``from atlas_runtime import measure as executor``
    （python/worker_op_measure.py:50）—— 「从包里取属性」。只要同一进程里有别的用例
    真的 import 过 ``atlas_runtime.measure``，包上那个属性就会赢过只改 ``sys.modules``
    的补丁 ⇒ 替身没生效，真执行器对着 ``model=object()`` 抛 RowError，
    红绿取决于用例顺序（不是被测行为）。这里同时换 sys.modules 与包属性并还原。
    """
    import atlas_runtime

    saved_module = sys.modules.get("atlas_runtime.measure", _MISSING)
    saved_attr = getattr(atlas_runtime, "measure", _MISSING)
    saved_torch = sys.modules.get("torch", _MISSING)
    sys.modules["atlas_runtime.measure"] = executor
    atlas_runtime.measure = executor
    sys.modules["torch"] = fake_torch()
    try:
        yield executor
    finally:
        if saved_module is _MISSING:
            sys.modules.pop("atlas_runtime.measure", None)
        else:
            sys.modules["atlas_runtime.measure"] = saved_module
        if saved_attr is _MISSING:
            try:
                del atlas_runtime.measure
            except AttributeError:
                pass
        else:
            atlas_runtime.measure = saved_attr
        if saved_torch is _MISSING:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved_torch


class WorkerMeasureTests(unittest.TestCase):
    def make_runner(self, worker):
        args = types.SimpleNamespace(device="cpu", snapshot_id="s1", rowset="", cut=0,
                                     n=1, rows="", template="", tokenizer="", seg_names="")
        runner = worker.Worker(args)
        runner.load = lambda spec, adapter="": types.SimpleNamespace(
            model=object(), manifest={"weight_hash": "test-hash"})
        runner.script_line = lambda req: "test-worker --request ..."
        return runner

    def run_worker_stream(self, request):
        with tempfile.TemporaryDirectory() as workdir:
            # 空 numpy 替身：让进程能起来；这些用例都不会真的编码值。
            (Path(workdir) / "numpy.py").write_text("", encoding="utf-8")
            env = os.environ.copy()
            env["PYTHONPATH"] = workdir
            env.pop("ATLAS_RUNTIME_ROOT", None)
            return subprocess.run(
                [sys.executable, "-B", str(WORKER_PATH), "--device", "cpu"],
                cwd=workdir, env=env, input=json.dumps(request) + "\n",
                text=True, capture_output=True, check=False,
            )

    def test_measure_plan_file_emits_bundle_and_done(self):
        """计划文件 ⇒ 每条通路一份**原始激活** bundle + done（带收据）。

        PY-1 之后这条用例的主体没变（计划 ⇒ 读数 ⇒ done），但断言换成 L1 契约：
          * 值必须是执行器读到的张量本身（逐位等于替身给的），**不是** rms、
            **不是**跨行均值 —— 折叠就是把 L2 搬回 Python；
          * ``aggregation`` 必须是 ``none``（原来这里是 ``mean_over_rows``）；
          * 退役的 ``measure.<量>``（Python 算好的每通路一个均值向量）不许回来。
        """
        worker = load_worker()
        runner = self.make_runner(worker)
        executor = fake_measure()
        plan = {
            "schema": "atlas.observation_plan/1",
            "model": "synth:dense",
            "n_items": 2, "n_ready": 2, "n_missing": 0,
            "items": [
                {"quantity": "rms_norm", "path": "norm:L", "pathway_id": "model.layers.10",
                 "computes": "rms_norm", "unit": "norm", "estimator": "rms", "scope": "n/a",
                 "status": "ready"},
                {"quantity": "rms_norm", "path": "norm:L", "pathway_id": "model.layers.2",
                 "computes": "rms_norm", "unit": "norm", "estimator": "rms", "scope": "n/a",
                 "status": "ready"},
            ],
        }
        with tempfile.TemporaryDirectory() as workdir:
            plan_path = Path(workdir) / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            request = {"op": "measure", "model": "synthetic", "plan": str(plan_path),
                       "rowset": "test", "input_ids": [1, 2, 3], "cut": 2}
            with faked_executor(executor):
                out = runner.handle(request)

        bundles = [r["bundle"] for r in out if "bundle" in r]
        keys = sorted(b["key"] for b in bundles)
        by_pathway = {b["meta"]["pathway"]: b for b in bundles}
        self.assertEqual(sorted(by_pathway), ["model.layers.10", "model.layers.2"])
        self.assertEqual(len(by_pathway), len(bundles), bundles)
        # 每条通路一份自己的 bundle（旧版把两条通路折进同一个 module 轴的均值向量）。
        # 注意：key 目前只有 `measure.<量>.<读数>`，通路名只在 meta.pathway 上 ——
        # 两条通路就会出两个同名 key（PROTOCOL §1.3.2 要求 key 全局唯一），
        # 这是生产侧未收口的地方（python/worker_op_measure.py:136），不在测试里发明 key。
        self.assertTrue(all(k.startswith("measure.rms_norm.") for k in keys), keys)
        # 退役的 L2 bundle（Python 折叠出的每通路一个均值）不许回来
        self.assertNotIn("measure.rms_norm", keys, keys)
        for pathway, bundle in by_pathway.items():
            self.assertEqual(bundle["kind"], "matrix", pathway)
            self.assertEqual(bundle["level"], "l1", pathway)
            # 读数的单位由读数自己声明（激活是 scalar）；量的单位（norm）留在计划里
            self.assertEqual(bundle["unit"], "scalar", pathway)
            # 量的单位（norm）不在读数上：读数只带着**它来自哪份计划**，
            # 那条 unit 由 IR 求值时按计划项的身份取（PY-1：读数不带派生量的单位）。
            self.assertEqual(bundle["caliber"]["extra"]["plan"], str(plan_path), pathway)
            self.assertEqual(bundle["axes"]["position"]["labels"], [0, 1, 2], pathway)
            self.assertEqual(bundle["value"]["shape"], [3, 3], pathway)
            self.assertEqual(bundle["caliber"]["aggregation"], "none", pathway)
            self.assertEqual(bundle["caliber"]["n"], 3, pathway)
            self.assertEqual(bundle["caliber"]["estimator"], "rms", pathway)
            self.assertEqual(wire_values(bundle),
                             [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
                             if pathway == "model.layers.10" else
                             [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]], pathway)
            # L2 的唯一合法来源是 IR 保障器；贴一个 IR 文件名不算用了 IR。
            self.assertEqual(bundle["meta"]["derived_by"], "atlas ir derive", pathway)
            self.assertEqual(bundle["meta"]["ir_level"], "l1", pathway)
            self.assertTrue(bundle["caliber"]["extra"]["ir_formula"], pathway)
            self.assertEqual(bundle["caliber"]["extra"]["level"], "l1", pathway)
            self.assertEqual(bundle["caliber"]["extra"]["computes"], "rms_norm", pathway)
            # 数值 dtype 由执行器声明并写进口径（比较时校验精度可比）。
            self.assertEqual(bundle["caliber"]["extra"]["source_dtype"],
                             executor.EXECUTOR_VALUE_DTYPE)
            # PY-9 收据：样本身份 + 成本，逐行记
            self.assertEqual(len(bundle["caliber"]["extra"]["token_sha256"]), 64, pathway)
            self.assertEqual(bundle["caliber"]["extra"]["execution_receipt"]["n_forward"], 1)
        self.assertEqual(out[-1]["done"]["n_rows"], 1)
        self.assertEqual(out[-1]["done"]["n_skipped"], 0)
        self.assertEqual(out[-1]["done"]["n_errors"], 0)
        # 计划原样交给执行器；cut 只截 token。
        self.assertEqual(len(executor.calls), 1)
        self.assertEqual(executor.calls[0]["plan"][1]["computes"], "rms_norm")
        self.assertEqual([int(v) for v in executor.calls[0]["ids"].values[0]],
                         [1, 2], executor.calls[0]["ids"].values)

    def test_measure_multi_row_request_keeps_rows_apart(self):
        """多行请求 ⇒ 每行一条读数，绝不折叠成一行（跨行均值是 L2，归 IR）。

        这条用例原来不存在，因为旧 worker 就是靠 ``mean_over_rows`` 把多行合成一条
        ``measure.<量>``。PY-1 之后「不合并」本身成了契约 ⇒ 直接钉住它。
        """
        worker = load_worker()
        runner = self.make_runner(worker)
        seen = []

        def row_reading(row):
            payload = _arr([[float(row)], [float(row) + 1.0]])
            return {"readings": {"activations": payload}, "level": "l1",
                    "computes": "rms_norm", "read": "activations",
                    "ir_formula": "mean(norm(x, feature) .* norm(x, feature))",
                    "needs_formula": ""}

        executor = types.ModuleType("atlas_runtime.measure")
        executor.EXECUTOR_VALUE_DTYPE = "float32"

        def run_plan(model, ids, plan, eval_pos=None):
            row = len(seen)
            seen.append(ids)
            return {"rms_norm": {"model.layers.2": row_reading(row)}}, []

        executor.run_plan = run_plan
        request = {"op": "measure", "model": "synthetic", "rowset": "test",
                   "input_ids": [[1, 2], [3, 4]],
                   "plan": {"items": [{"quantity": "rms_norm", "pathway_id": "model.layers.2",
                                       "computes": "rms_norm", "unit": "norm",
                                       "estimator": "rms", "status": "ready"}]}}
        with faked_executor(executor):
            out = runner.handle(request)

        keys = sorted(b["bundle"]["key"] for b in out if "bundle" in b)
        self.assertEqual(keys, ["measure.rms_norm.activations@r0",
                                "measure.rms_norm.activations@r1"], keys)
        for entry in out:
            bundle = entry.get("bundle")
            if not bundle:
                continue
            self.assertEqual(bundle["caliber"]["aggregation"], "none")
            self.assertNotIn("mean_over_rows", json.dumps(bundle["caliber"]))
        self.assertEqual(out[-1]["done"]["n_rows"], 2, out[-1]["done"])
        self.assertEqual(len(seen), 2, seen)

    def test_measure_missing_item_is_reported_not_zero_filled(self):
        worker = load_worker()
        runner = self.make_runner(worker)
        executor = fake_measure(values={}, missing=[{
            "quantity": "logit_entropy", "path": "head",
            "reason": "通用执行器没有 computes='nope' 的算法（契约表里没有）"}])
        request = {
            "op": "measure", "model": "synthetic", "rowset": "test", "input_ids": [5],
            "plan": {"schema": "atlas.observation_plan/1", "items": [
                {"quantity": "logit_entropy", "path": "head", "pathway_id": "head",
                 "computes": "nope", "status": "ready"}]},
        }
        with faked_executor(executor):
            out = runner.handle(request)

        errors = [r["error"] for r in out if "error" in r]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["type"], "Missing")
        self.assertIn("契约表", errors[0]["message"])
        self.assertIn("measure logit_entropy", errors[0]["where"])
        self.assertFalse([r for r in out if "bundle" in r])
        self.assertEqual(out[-1]["done"]["n_errors"], 1)
        self.assertEqual(out[-1]["done"]["n_rows"], 1)

    def test_measure_without_torch_reports_a_dependency_error(self):
        worker = load_worker()
        runner = self.make_runner(worker)
        runner.load = lambda *args, **kwargs: self.fail("装载不能先于依赖检查开始")
        request = {
            "op": "measure", "model": "synthetic", "rowset": "test", "input_ids": [1],
            "plan": {"items": [{"quantity": "rms_norm", "pathway_id": "m", "computes": "rms_norm"}]},
        }
        with patch.dict(sys.modules, {"torch": None}):
            with self.assertRaisesRegex(RuntimeError, "torch"):
                runner.handle(request)

    def test_measure_without_plan_emits_one_error_line(self):
        result = self.run_worker_stream({"op": "measure", "model": "synthetic"})
        self.assertEqual(result.returncode, 0, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["error"]["type"], "ValueError")
        self.assertIn("plan", events[0]["error"]["message"])
        self.assertTrue(events[0]["error"]["where"].startswith("measure"))
        self.assertNotIn("done", events[0])

    def test_measure_without_model_emits_one_error_line(self):
        result = self.run_worker_stream({
            "op": "measure",
            "plan": {"items": [{"quantity": "rms_norm", "computes": "rms_norm"}]},
        })
        self.assertEqual(result.returncode, 0, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["error"]["type"], "ValueError")
        self.assertIn("model", events[0]["error"]["message"])

    def test_unknown_op_is_still_rejected(self):
        result = self.run_worker_stream({"op": "bogus", "model": "synthetic"})
        self.assertEqual(result.returncode, 0, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["error"]["type"], "ValueError")
        self.assertIn("未知 op", events[0]["error"]["message"])
        # 拒绝消息本身就是「已实现清单」：intervene / capture 现在在里面。
        message = events[0]["error"]["message"]
        for implemented in ("probe", "declare", "observe", "measure",
                            "intervene", "capture", "ping"):
            self.assertIn(implemented, message)
        self.assertNotIn("done", events[0])

    def test_intervene_reaches_the_worker_dispatch_not_the_unknown_op_branch(self):
        """op=intervene 已接线：它不再是『未知 op』。

        本用例只在 stdlib 层验到分派这一步——臂的形状校验要真 torch（`intervention`
        模块 import torch），那部分在
        `integration/tests/test_worker_intervene_e2e.py` 里按 NDJSON 全链路验。
        """
        result = self.run_worker_stream({"op": "intervene", "model": "synthetic"})
        self.assertEqual(result.returncode, 0, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(events), 1, events)
        self.assertNotIn("未知 op", events[0]["error"]["message"])
        self.assertIn("intervene", events[0]["error"]["where"])


if __name__ == "__main__":
    unittest.main()
