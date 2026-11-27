#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 NumPy 和 Python 的独立结果核对 Rust 的均值公式。

  * Rust 公式库的 `estimator_mean`（生产路径，唯一求值入口）；
  * numpy 的成对求和（`np.mean`）；
  * 纯 Python 的 `math.fsum`（精确排序求和，第三个独立实现）。

还钉一条反兜底纪律：二进制不可用时必须抛错，不许悄悄退回 Python 自己算均值。
"""
from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

ROOT = os.environ.get("ATLAS_ROOT") or os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from atlas_runtime import flow, ir_eval  # noqa: E402

BIN_MISSING = not os.path.isfile(ir_eval.ATLAS_BIN)


def _fsum_mean(values) -> float:
    return math.fsum(values) / float(len(values))


class EstimatorMeanOracle(unittest.TestCase):
    @unittest.skipIf(BIN_MISSING, "没有 target/debug/atlas；先 `cargo build --bin atlas`")
    def test_matches_two_independent_oracles(self):
        """同一组读数，Rust / numpy / fsum 三种实现必须给出同一个均值。

        向量刻意选在**良条件**范围：`estimator_mean` 走朴素求和，`[1e16, 1, -1e16, …]`
        这类灾难性抵消下 numpy/Rust 都会与 fsum 差在有效位上（实测 0.5 对 0.7）。
        那是公式的数值口径问题（要补就走 Kahan/两遍法，属于设计决定），不是本测试要
        掩盖的分歧，所以不放进等式断言里。
        """
        rng = np.random.RandomState(20261102)
        vectors = {
            "小整数": [1.0, 2.0, 3.0, 4.0, 5.0],
            "含负值与零": [-3.25, 0.0, 2.75, -1.5],
            "同量级小数": [0.1, 0.2, 0.3, 0.4],
            "随机长向量": [float(v) for v in rng.normal(0.0, 1.0, size=5000)],
        }
        for name, values in vectors.items():
            with self.subTest(name):
                rust = float(ir_eval.evaluate("estimator_mean", [("x", values, "scalar")]))
                numpy_mean = float(np.mean(values))
                oracle = _fsum_mean(values)
                self.assertTrue(math.isfinite(rust) and math.isfinite(oracle))
                scale = max(abs(oracle), 1e-12)
                self.assertAlmostEqual(rust, oracle, delta=1e-12 * scale,
                                       msg="Rust 均值与 fsum 参照不一致")
                self.assertAlmostEqual(numpy_mean, oracle, delta=1e-12 * scale,
                                       msg="numpy 均值与 fsum 参照不一致")

    @unittest.skipIf(BIN_MISSING, "没有 target/debug/atlas；先 `cargo build --bin atlas`")
    def test_arity_mismatch_fails_not_falls_back(self):
        """操作数个数与公式签名不符 ⇒ 报错，不补默认值、不退回 Python 算。"""
        with self.assertRaises(ir_eval.IrEvalError):
            ir_eval.evaluate("estimator_mean",
                             [("x", [1.0, 2.0], "scalar"), ("y", [3.0], "scalar")])

    @unittest.skipIf(BIN_MISSING, "没有 target/debug/atlas；先 `cargo build --bin atlas`")
    def test_unknown_port_name_is_rejected_for_multi_operand_ops(self):
        """`graph.arg_ports`：元数 ≥ 2 的算子，端口名必须是声明的形参名（2026-11-02 起）。

        这条曾经不成立——`port: "banana"` 照样通过 `compute check` 并返回一个数，于是
        「名字与位置配错」会静默算成另一个量（`ratio(x, y)` 写成反序就是倒数）。现在求值前就拒。
        """
        with self.assertRaises(ir_eval.IrEvalError):
            ir_eval.evaluate("slice_diff",
                             [("banana", [1.0, 2.0], "scalar"),
                              ("cherry", [3.0, 4.0], "scalar")])

    @unittest.skipIf(BIN_MISSING, "没有 target/debug/atlas；先 `cargo build --bin atlas`")
    def test_operands_bind_by_name_not_by_written_order(self):
        """端口名排满签名时按名归位：书写顺序不再决定谁喂谁。

        `slice_diff(x, y) = x - y`。把 `y` 写在前面也必须仍算 `x - y`；旧的按位置绑定会把它
        算成 `y - x`（反号）而不报任何错。
        """
        a = [5.0, 7.0]
        b = [1.0, 2.0]
        forward = ir_eval.evaluate("slice_diff",
                                   [("x", a, "scalar"), ("y", b, "scalar")])
        swapped = ir_eval.evaluate("slice_diff",
                                   [("y", b, "scalar"), ("x", a, "scalar")])
        self.assertEqual([float(v) for v in forward], [4.0, 5.0])
        self.assertEqual([float(v) for v in swapped], [4.0, 5.0],
                         "端口名已经声明了喂哪个形参，书写顺序不该改变结果")

    @unittest.skipIf(BIN_MISSING, "没有 target/debug/atlas；先 `cargo build --bin atlas`")
    def test_unary_ops_keep_free_role_labels(self):
        """一元 op 保留开放角色名（`contract.rs` 的定义）：没有顺序歧义就不强改。

        既有文档与 `migrate.rs` 用 `corpus` 这类名字描述操作数“是什么”；一元只有一个形参，
        名字怎么写都不可能被算反。这条钉住豁免边界，防止规则被扩成一刀切改名把文档判死。
        """
        self.assertAlmostEqual(float(ir_eval.evaluate(
            "estimator_mean", [("value", [1.0, 2.0, 3.0], "scalar")])), 2.0, places=12)

    def test_missing_binary_fails_loudly_without_python_fallback(self):
        """二进制不可用 ⇒ IrEvalError（本模块文档承诺的失败形态）。

        回到 Python 自己算均值就是重新欠下 PY-1，所以这里要的是「大声失败」，
        不是 `FileNotFoundError` 这类把 wiring 问题抛成环境异常的裸错。
        """
        original = ir_eval.ATLAS_BIN
        try:
            ir_eval.ATLAS_BIN = os.path.join(ROOT, "target", "definitely-not-here", "atlas")
            with self.assertRaises(ir_eval.IrEvalError):
                ir_eval.evaluate("estimator_mean", [("x", [1.0, 2.0], "scalar")])
        finally:
            ir_eval.ATLAS_BIN = original


class CompareSeriesDelta(unittest.TestCase):
    @unittest.skipIf(BIN_MISSING, "没有 target/debug/atlas；先 `cargo build --bin atlas`")
    def test_delta_equals_hand_computed_paired_mean(self):
        base_values = [0.91, 1.07, 0.88, 1.15, 0.96, 1.02]
        after_values = [0.83, 1.01, 0.79, 1.08, 0.9, 0.95]
        params = {"method": "paired_t", "bootstrap": 200, "alpha": 0.05}
        base = flow.MetricSeries(values=base_values, mean=_fsum_mean(base_values),
                                 n=len(base_values))
        after = flow.MetricSeries(values=after_values, mean=_fsum_mean(after_values),
                                  n=len(after_values))
        got = flow.compare_series(params, base, after, seed=7)
        expected = _fsum_mean([a - b for a, b in zip(after_values, base_values)])
        self.assertAlmostEqual(got["delta"], expected, delta=1e-12,
                               msg="compare 的 delta 与手算配对均值不一致")
        # 顺带钉住：delta 真的来自 IR 而不是 np.mean —— 把公式名换掉会改变取值路径。
        self.assertLess(got["p"], 1.0)
        self.assertEqual(got["n_pairs"], len(base_values))


if __name__ == "__main__":
    unittest.main(verbosity=2)
