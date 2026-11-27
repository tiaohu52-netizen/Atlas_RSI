"""``op=intervene`` 的真机端到端（CPU / ``synth:dense``）+ FC0 读数对账。

为什么单独立一个文件：
  * FC0（[STATUS_EVIDENCE_ENVELOPE_20261030.md](../STATUS_EVIDENCE_ENVELOPE_20261030.md) §2）
    要的是**worker 的读数与独立 next-token 参照一致**。参照必须在测试里用另一条
    算术路径（纯 numpy 的逐位置交叉熵）重算一遍，而不是复用同一个探针——
    否则「对账」只是自己跟自己对账。
  * 干预臂的模块名来自**模型自己的声明**（roles），测试里也不硬编码层路径。

**契约（设计 §3.2 PY-1 之后）**：worker 交的是每条臂**读到的 L1 张量**
``intervene.logits`` / ``intervene.target`` / ``intervene.eval_mask``；原来的
``intervene.nll`` / ``intervene.entropy`` / ``intervene.hit`` 是 Python 算好的 L2 ⇒ 退役。
于是 FC0 对账改成两段分开证：
  (1) **L1**：bundle 里的 logits 必须与另起一次独立前向读到的 logits 逐位一致；
  (2) **L2**：把这份 L1 交给唯一的 ``atlas`` 按 IR 公式（``atlas.nll`` / ``atlas.nll_mean`` /
      ``atlas.softmax_entropy``，即 ``ir/probe_readout_nll.json`` 与
      ``ir/probe_readout_entropy.json`` 点名的那几条）求值，再与测试侧独立参照、
      与文档记录值对账。
测试自己算参照值是允许的（设计 §3.3 把 ``tests/`` 排除在源码闸之外；
历史验收脚本已于 2026-11-05 归档，当前 IR 保障器是 `atlas ir derive`），
运行时里一个算式都没有。

文档记录的参照值（同一模型 ``d6e1dc051a1ee99e``、输入 ``[1,2,3,4,5,6]``、CPU）：
  NLL   4.133929252624512
  熵    4.0153093338012695
  旧双移位（bug）  4.105050563812256
"""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKER_PATH = ROOT / "python" / "atlas_worker.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import numpy as np
    import torch
except Exception as exc:  # pragma: no cover - 环境缺依赖时跳过，不出红
    np = None
    torch = None
    _TORCH_ERROR = exc
else:
    _TORCH_ERROR = None

IDS = [1, 2, 3, 4, 5, 6]
REFERENCE_NLL = 4.133929252624512        # §2 表：独立参照 == worker
REFERENCE_ENTROPY = 4.0153093338012695   # §2 表
INDEPENDENT_F64_NLL = 4.1339287757873535  # DESIGN §8-2 的独立参照（f64 路径）
LEGACY_DOUBLE_SHIFT_NLL = 4.105050563812256   # §8-2 的 bug 值（对账必须离开它）
#: PY-1 之后 worker 只交这三条 L1 读数，单位由探针自己声明。
L1_FIELDS = ("logits", "target", "eval_mask")
L1_UNITS = {"logits": "scalar", "target": "index", "eval_mask": "flag"}
#: 退役的 L2 bundle key：它们只允许出现在 IR 文档里。
RETIRED_L2_KEYS = ("intervene.nll", "intervene.entropy", "intervene.hit")


def load_worker():
    spec = importlib.util.spec_from_file_location("atlas_worker_intervene_e2e", WORKER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worker_args():
    return types.SimpleNamespace(device="cpu", snapshot_id="fc0", rowset="", cut=0,
                                 n=1, rows="", template="", tokenizer="", seg_names="",
                                 guard_pct=92.0)


def independent_next_token_per_position(logits, ids):
    """逐位置 next-token 参照（纯 numpy）：位置 t 的 logits 预测 ``ids[t+1]``。

    与探针的差别是**口径由这条路径自己定义一次**：
      nll_t = -log softmax(logits_t)[ids_{t+1}]，熵 = -sum p log p。
    这里没有任何 ``roll``，也没有第二次移位。返回**逐位置**两条数组，
    这样测试能与 Rust 的逐位置读数**逐位**对账，而不是只对比一个均值。
    """
    table = np.asarray(logits, dtype=np.float64)          # [T, V]
    targets = np.asarray(ids[1:], dtype=np.int64)          # 前 T-1 个位置各预测下一个
    shifted = table[: len(targets), :]
    maxes = shifted.max(axis=1, keepdims=True)
    exps = np.exp(shifted - maxes)
    log_probs = (shifted - maxes) - np.log(exps.sum(axis=1, keepdims=True))
    picked = log_probs[np.arange(len(targets)), targets]
    probs = np.exp(log_probs)
    return -picked, -(probs * log_probs).sum(axis=1)


def independent_next_token_reference(logits, ids):
    """§2 的参照：逐位置 NLL / 熵各自对 t = 0..T-2 取平均。"""
    nll, entropy = independent_next_token_per_position(logits, ids)
    return float(nll.mean()), float(entropy.mean())


@unittest.skipIf(torch is None, "没有 torch：%s" % _TORCH_ERROR)
class WorkerInterveneE2E(unittest.TestCase):
    def setUp(self):
        self.worker = load_worker()
        self.runner = self.worker.Worker(worker_args())
        self.loaded = self.runner.load("synth:dense")
        self.model = self.loaded.model
        self.manifest = self.loaded.manifest or {}

    # ---- helpers ----
    def request(self, primitives, **extra):
        req = {"op": "intervene", "model": "synth:dense", "input_ids": list(IDS),
               "rowset": "request:input_ids", "primitives": primitives}
        req.update(extra)
        return req

    def arm_from_declaration(self, primitive="ablate", lo=8, hi=16, where="input"):
        """模块名取自模型**自己的声明**（roles），不是测试里硬编码的层路径。"""
        roles = self.manifest.get("roles") or {}
        names = sorted(roles.get("attention-like") or [])
        self.assertTrue(names, "声明里没有 attention-like 角色：%r" % (sorted(roles),))
        return {"module": names[0], "primitive": primitive,
                "slice": {"dim": [lo, hi]}, "where": where}

    def bundles(self, out):
        return {b["bundle"]["key"]: b["bundle"] for b in out if "bundle" in b}

    def errors(self, out):
        return [e["error"] for e in out if "error" in e]

    def decode(self, bundle):
        value = bundle["value"]
        dtype = {"f64": "<f8", "f32": "<f4", "i64": "<i8"}[value["dtype"]]
        return np.frombuffer(base64.b64decode(value["data_base64"]), dtype=dtype)

    def matrix(self, bundle):
        """解回**带形状**的数组（臂轴在第 0 维）。"""
        return self.decode(bundle).reshape(bundle["value"]["shape"])

    def per_arm(self, out, reading):
        """``(臂标签 ⇒ 该臂这条 L1 读数, bundle)``；单行请求 key 不带 ``@r<i>``。"""
        bundle = self.bundles(out)["intervene.%s" % reading]
        labels = bundle["axes"]["arm"]["labels"]
        values = self.matrix(bundle)
        self.assertEqual(values.shape[0], len(labels), (labels, values.shape))
        return {label: values[i] for i, label in enumerate(labels)}, bundle

    def assert_l1_contract(self, out, n_arms, n_positions):
        """PY-1 的 L1 契约：三条读数齐、单位/层级/轴/形状对，退役的 L2 key 不许在场。"""
        bundles = self.bundles(out)
        self.assertEqual(sorted(bundles), sorted("intervene.%s" % f for f in L1_FIELDS),
                         sorted(bundles))
        for retired in RETIRED_L2_KEYS:
            self.assertNotIn(retired, bundles)
        for reading in L1_FIELDS:
            bundle = bundles["intervene.%s" % reading]
            self.assertEqual(bundle["unit"], L1_UNITS[reading], reading)
            self.assertEqual(bundle["level"], "l1", reading)
            self.assertEqual(bundle["meta"]["ir_level"], "l1", reading)
            self.assertEqual(bundle["caliber"]["aggregation"], "none_per_arm_readings", reading)
            self.assertEqual(bundle["meta"]["primary_axis"], "arm", reading)
            shape = [n_arms, n_positions] + ([len(bundle["axes"]["vocab"]["labels"])]
                                             if reading == "logits" else [])
            self.assertEqual(bundle["value"]["shape"], shape, (reading, bundle["value"]["shape"]))
            self.assertEqual(bundle["axes"]["arm"]["labels"][0], "baseline", reading)
            self.assertTrue(bundle["caliber"]["extra"]["ir_docs"], reading)
            self.assertEqual(bundle["caliber"]["extra"]["ir_docs_missing"], [], reading)
        return bundles

    def ir(self, formula, args, out_unit):
        """把 L1 读数交给唯一的 ``atlas`` 按 IR 公式求值（数学住在公式数据里）。"""
        try:
            from atlas_runtime import ir_eval
        except ImportError as exc:                       # 运行时缺依赖 ⇒ 明确失败原因
            self.fail("没有 atlas_runtime ⇒ IR 求值通道不可用：%s" % exc)
        if not os.path.exists(ir_eval.ATLAS_BIN):
            self.skipTest("没有单一入口二进制 %s ⇒ IR 求值这条路没法验" % ir_eval.ATLAS_BIN)
        return ir_eval.evaluate(formula, args, out_unit=out_unit)

    def ir_nll_from_reading(self, arm_logits, arm_target):
        """**worker 的 L1 读数** ⇒ IR ``atlas.nll`` 的逐位置读数（不做第二次移位）。"""
        rows, picked = self.next_token_pair(arm_logits, arm_target)
        return np.asarray(self.ir("nll", [
            ("logits", rows.tolist(), "scalar"),
            ("target", picked, "index")], out_unit="nll"), dtype=np.float64)

    def ir_nll_mean_from_reading(self, arm_logits, arm_target):
        """同上，取 ``atlas.nll_mean``（标量读数 = perplexity 的基元）。"""
        rows, picked = self.next_token_pair(arm_logits, arm_target)
        return float(self.ir("nll_mean", [
            ("logits", rows.tolist(), "scalar"), ("target", picked, "index")],
            out_unit="nll"))

    def ir_entropy_from_reading(self, arm_logits, arm_target):
        """同上，逐位置 ``atlas.softmax_entropy``（``ir/probe_readout_entropy.json``）。"""
        rows, _picked = self.next_token_pair(arm_logits, arm_target)
        return np.asarray([self.ir("softmax_entropy", [("logits", row.tolist(), "scalar")],
                                   out_unit="nat")
                           for row in rows], dtype=np.float64)

    @staticmethod
    def next_token_pair(logits, target):
        """按 ``logits[t]`` 预测 ``target[t+1]`` 切片 ⇒ 送给 IR 的 [T-1, V] 与 [T-1]。"""
        target = [int(t) for t in np.asarray(target, dtype=np.int64)]
        return (np.asarray(logits, dtype=np.float64)[: len(target) - 1, :], target[1:])

    # ---- FC0 对账 ----
    def test_baseline_readout_matches_independent_next_token_reference(self):
        """worker 的 **L1 读数** + Rust 的 **IR 求值** == 独立参照 == 文档记录值。

        PY-1 之后这条义务拆成两段，两段都要成立：
          (1) bundle 里的 logits 必须与另起一次独立前向读到的逐位一致 ⇒ L1 没被动过；
          (2) 把这份 L1 交给 ``atlas`` 按 IR 公式求出的 NLL / 熵，必须与测试自己
              用纯 numpy 另算的一条路径**逐位**一致，并且落在文档记录值上。
        精度说明（实测，不是含糊话）：探针交出的 logits 是 **float32**，参照与 Rust
        求值都在 **float64** 上累加 ⇒ 残差是 f32 读数的舍入（实测 2.9e-7 对 §2 的
        ``4.133929252624512``、1.9e-7 对 §8-2 的 ``4.1339287757873535``），不是对齐差异；
        而**双移位的老 bug 值差 0.0288**，任何对齐错误都会跳出 1e-6 这条带。
        """
        with torch.no_grad():
            logits = self.model(input_ids=torch.tensor([IDS])).logits[0].float().cpu().numpy()
        ref_nll, ref_entropy = independent_next_token_reference(logits, IDS)
        ref_per_nll, ref_per_entropy = independent_next_token_per_position(logits, IDS)

        out = self.runner.handle(self.request([self.arm_from_declaration()]))
        self.assertEqual(out[-1]["done"]["n_errors"], 0, self.errors(out))
        # (1) L1 读数就是模型读数：与独立前向逐位一致（搬运，不重算）
        base_logits, bundle = self.per_arm(out, "logits")
        base_target, target_bundle = self.per_arm(out, "target")
        bundles = self.assert_l1_contract(out, n_arms=2, n_positions=len(IDS))
        self.assertEqual(base_target["baseline"].tolist(), IDS)
        self.assertTrue(np.array_equal(base_logits["baseline"], logits),
                        (base_logits["baseline"][:1], logits[:1]))

        # (2) L2 由 Rust 按 IR 求值：输入是 **worker 交出的那份 L1**，
        #     参照是测试自己用 numpy 另算的一条 ⇒ 两者逐位对账。
        ir_nll = self.ir_nll_from_reading(base_logits["baseline"], base_target["baseline"])
        self.assertEqual(ir_nll.shape, ref_per_nll.shape)
        np.testing.assert_allclose(ir_nll, ref_per_nll, rtol=0, atol=1e-9)
        ir_entropy = self.ir_entropy_from_reading(base_logits["baseline"],
                                                  base_target["baseline"])
        np.testing.assert_allclose(ir_entropy, ref_per_entropy, rtol=0, atol=1e-9)
        baseline_nll = self.ir_nll_mean_from_reading(base_logits["baseline"],
                                                    base_target["baseline"])
        baseline_entropy = float(ir_entropy.mean())
        print("\nFC0 对账  IR NLL=%.16g  独立参照 NLL=%.16g  文档 NLL=%.16g"
              % (baseline_nll, ref_nll, REFERENCE_NLL))
        print("FC0 对账  IR 熵=%.16g  独立参照 熵=%.16g  文档 熵=%.16g"
              % (baseline_entropy, ref_entropy, REFERENCE_ENTROPY))

        # (a) Rust 求值 vs 测试内独立重算（同一条对齐口径，两次实现）
        self.assertAlmostEqual(baseline_nll, ref_nll, delta=1e-6)
        self.assertAlmostEqual(baseline_entropy, ref_entropy, delta=1e-6)
        # (b) 独立重算 vs 文档记录值（同一权重哈希 d6e1dc051a1ee99e）
        self.assertEqual(self.manifest.get("weight_hash"), "d6e1dc051a1ee99e")
        self.assertAlmostEqual(baseline_nll, REFERENCE_NLL, delta=1e-6)
        self.assertAlmostEqual(ref_nll, INDEPENDENT_F64_NLL, delta=1e-6)
        self.assertAlmostEqual(ref_entropy, REFERENCE_ENTROPY, delta=1e-6)
        # (c) 对齐本身：参照必须正好覆盖 T-1 个 next-token 位置，且 IR 的逐位读数
        #     与这条独立实现覆盖的位置数一致
        n_positions = len(logits) - 1
        per_position = self.per_position_next_token_nll(logits, IDS)
        self.assertEqual(len(per_position), n_positions)
        self.assertEqual(len(ir_nll), n_positions)
        self.assertAlmostEqual(float(np.mean(per_position)), ref_nll, places=12)
        # (d) 双移位的老 bug 必须已经离开（差 0.0288，不是浮点噪声）
        self.assertGreater(abs(baseline_nll - LEGACY_DOUBLE_SHIFT_NLL), 1e-3)
        # (e) worker 侧没有把 L2 折叠回来：Bundle 的值宽度就是张量本身，
        #     位置掩码是请求里的原值（全 1 ⇒ 每个位置都参与评测，一个都不丢）
        self.assertEqual(bundle["value"]["dtype"], "f32")
        self.assertEqual(bundle["value"]["shape"],
                         [2, len(IDS), len(bundle["axes"]["vocab"]["labels"])])
        self.assertEqual(bundle["caliber"]["extra"]["level"], "l1")
        self.assertEqual(target_bundle["unit"], "index", target_bundle["unit"])
        masks = self.matrix(bundles["intervene.eval_mask"])
        self.assertTrue(np.array_equal(masks, np.ones_like(masks)), masks)

    def per_position_next_token_nll(self, logits, ids):
        """逐位置 next-token NLL（纯 numpy）；用于证明**覆盖了多少个位置**。"""
        table = np.asarray(logits, dtype=np.float64)[: len(ids) - 1]
        targets = np.asarray(ids[1:], dtype=np.int64)
        maxes = table.max(axis=1, keepdims=True)
        exps = np.exp(table - maxes)
        log_probs = (table - maxes) - np.log(exps.sum(axis=1, keepdims=True))
        return -log_probs[np.arange(len(targets)), targets]

    def test_batch_for_does_not_roll_and_covers_every_prediction(self):
        """FC0 的两条硬要求：目标不移位（由探针移一次），位置掩码不少覆盖一项。"""
        batch = self.runner.batch_for(IDS, "request:input_ids")
        self.assertEqual(batch.input_ids.tolist(), batch.target_ids.tolist())
        self.assertEqual([int(v) for v in batch.positions[0]], [1] * len(IDS))
        self.assertEqual(batch.extra["rowset"], "request:input_ids")
        with torch.no_grad():
            n_logits = int(self.model(input_ids=batch.input_ids).logits.shape[1])
        # 探针切 [1:] 之后剩下的预测位必须正好是 n_logits - 1（一个都不丢）
        self.assertEqual(int((batch.positions[:, 1:] & (batch.target_ids[:, 1:] >= 0)).sum()),
                         n_logits - 1)

    def test_entropy_is_finite_and_counted_when_missing(self):
        """熵必须是有限值（FC0 §8-1 的 ``log(log p)`` bug）；缺量要计入 n_errors。

        PY-1 之后熵不在 worker 里 ⇒ 两条义务各自换地方钉，**都不放松**：
          * 有限性：对 worker 交出的 L1 logits 逐位置跑 IR ``atlas.softmax_entropy``，
            每个读数都必须有限（log(log p) 那类写法会直接出 -inf/NaN）；
          * 缺量计数：把探针改成不产出**声明的 L1 读数** ``logits``，要求 error 行在、
            计数不为 0、缺的那条读数整体不产出、别的读数照出。
        """
        out = self.runner.handle(self.request([self.arm_from_declaration()]))
        self.assert_l1_contract(out, n_arms=2, n_positions=len(IDS))
        base_logits, bundle = self.per_arm(out, "logits")
        base_target, _ = self.per_arm(out, "target")
        values = self.ir_entropy_from_reading(base_logits["baseline"], base_target["baseline"])
        self.assertEqual(len(values), len(IDS) - 1, values)
        self.assertTrue(np.all(np.isfinite(values)), values)
        # 双臂都有限：改写臂不是基线的复制，它的熵同样得是有限数
        arm_label = bundle["axes"]["arm"]["labels"][1]
        arm_values = self.ir_entropy_from_reading(base_logits[arm_label], base_target[arm_label])
        self.assertTrue(np.all(np.isfinite(arm_values)), arm_values)

        # 探针不再产出某条 L1 读数时：error 行必须出现，并且被 done 数到（§8-3 的 bug）
        import atlas_runtime.probes.readout as readout_mod
        original = readout_mod.ReadoutProbe

        class NoLogits(original):
            def collect(self, ctx):
                return [b for b in original.collect(self, ctx)
                        if not str(b.key).endswith(".logits")]

        readout_mod.ReadoutProbe = NoLogits
        try:
            broken = self.runner.handle(self.request([self.arm_from_declaration()]))
        finally:
            readout_mod.ReadoutProbe = original
        errors = self.errors(broken)
        self.assertTrue(any("logits" in str(e["message"]) for e in errors), broken)
        self.assertEqual(broken[-1]["done"]["n_errors"], len(errors))
        self.assertGreaterEqual(len(errors), 1)
        # 两条臂各缺一次 ⇒ 两条 Missing 行；缺的量不补零、不产出空 bundle
        self.assertTrue(all(e["type"] == "Missing" for e in errors), errors)
        self.assertEqual(len(errors), 2, errors)
        keys = sorted(self.bundles(broken))
        self.assertNotIn("intervene.logits", keys, keys)
        self.assertEqual(keys, sorted("intervene.%s" % f for f in ("target", "eval_mask")), keys)
        for retired in RETIRED_L2_KEYS:
            self.assertNotIn(retired, keys, keys)
        self.assertEqual(broken[-1]["done"]["readings_emitted"], ["eval_mask", "target"])

    # ---- 干预本身 ----
    def test_intervene_emits_per_arm_readouts_and_removes_hooks(self):
        """每条臂交 L1 读数（臂是 arm 轴）、成本进收据、钩子摘干净；行为确实变了。

        「读数真的变了」这条义务原来钉在 Python 算好的 ``intervene.nll`` 两个分量上，
        现在分三层证，一层都比一层少依赖实现：
          * L1 logits 逐臂不同（改写进了前向）；
          * L1 target / eval_mask 逐臂相同（改动只能来自改写本身，臂轴是对齐的）；
          * 由这两份 L1 走 IR 求出的逐位置 NLL 也不同 ⇒ 「行为变了」的结论有 Rust 侧的数。
        """
        before = [(n, dict(m._forward_hooks), dict(m._forward_pre_hooks))
                  for n, m in self.model.named_modules()]
        arm = self.arm_from_declaration()
        out = self.runner.handle(self.request([arm]))
        bundles = self.assert_l1_contract(out, n_arms=2, n_positions=len(IDS))
        labels = bundles["intervene.logits"]["axes"]["arm"]["labels"]
        self.assertEqual(labels[0], "baseline")
        self.assertEqual(labels[1], "%s:ablate[8:16]" % arm["module"])
        for bundle in bundles.values():
            self.assertEqual(bundle["caliber"]["extra"]["execution_receipt"]["n_forward"], 2,
                             bundle["key"])
        self.assertEqual(out[-1]["done"]["n_rows"], 1)
        self.assertEqual(out[-1]["done"]["n_errors"], 0, self.errors(out))
        self.assertEqual(out[-1]["done"]["readings_emitted"], sorted(L1_FIELDS))
        logits, _ = self.per_arm(out, "logits")
        targets, _ = self.per_arm(out, "target")
        masks, _ = self.per_arm(out, "eval_mask")
        self.assertFalse(np.allclose(logits["baseline"], logits[labels[1]]), labels)
        self.assertTrue(np.array_equal(targets["baseline"], targets[labels[1]]))
        self.assertTrue(np.array_equal(masks["baseline"], masks[labels[1]]))
        # 由 IR 求出的逐位置 NLL 也必须不同（不是把基线复制一遍冒充干预）
        base_nll = self.ir_nll_from_reading(logits["baseline"], targets["baseline"])
        arm_nll = self.ir_nll_from_reading(logits[labels[1]], targets[labels[1]])
        self.assertEqual(base_nll.shape, arm_nll.shape)
        self.assertFalse(np.allclose(base_nll, arm_nll, rtol=0, atol=1e-6),
                         (base_nll[:3], arm_nll[:3]))
        self.assertEqual([(n, dict(m._forward_hooks), dict(m._forward_pre_hooks))
                          for n, m in self.model.named_modules()], before)

    def test_missing_module_arm_is_an_error_row_not_a_fabricated_reading(self):
        arm = self.arm_from_declaration()
        arm["module"] = "model.layers.77.self_attn.o_proj"
        out = self.runner.handle(self.request([arm]))
        errors = self.errors(out)
        self.assertEqual(len(errors), 1, out)
        self.assertEqual(errors[0]["type"], "Missing")
        self.assertIn("model.layers.77", errors[0]["message"])
        bundles = self.assert_l1_contract(out, n_arms=1, n_positions=len(IDS))
        for bundle in bundles.values():
            self.assertEqual(bundle["axes"]["arm"]["labels"], ["baseline"], bundle["key"])
        self.assertEqual(out[-1]["done"]["n_errors"], 1)

    def test_request_validation_errors_come_back_as_error_lines(self):
        """conditions 形状的请求错误走 NDJSON：一条 error，不是空数组、不是 stdout 噪声。"""
        cases = [
            ({"op": "intervene", "model": "synth:dense", "input_ids": [1, 2, 3]}, "primitives"),
            ({"op": "intervene", "input_ids": [1, 2, 3], "primitives": []}, "model"),
            ({"op": "intervene", "model": "synth:dense", "primitives": [
                {"module": "layers.0", "primitive": "nope", "slice": {"dim": [0, 1]}}]},
             "原语表"),
            ({"op": "bogus", "model": "synth:dense"}, "未知 op"),
        ]
        for req, needle in cases:
            with self.subTest(op=req["op"], needle=needle):
                with tempfile.TemporaryDirectory() as workdir:
                    events = self.stream(req, workdir)
                self.assertEqual(len(events), 1, events)
                self.assertIn("error", events[0], events)
                self.assertEqual(events[0]["error"]["type"], "ValueError")
                self.assertIn(needle, events[0]["error"]["message"])

    def stream(self, request, workdir):
        env = os.environ.copy()
        env["ATLAS_RUNTIME_ROOT"] = str(ROOT)
        result = subprocess.run(
            [sys.executable, "-B", str(WORKER_PATH), "--device", "cpu"],
            cwd=workdir, env=env, input=json.dumps(request, ensure_ascii=False) + "\n",
            text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]


if __name__ == "__main__":
    unittest.main()
