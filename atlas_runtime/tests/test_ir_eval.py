"""`ir_eval`：Python 产 L1、Rust 按 IR 公式算 L2 这条通道自己的测试（设计 PY-1 / PY-4）。

这里钉住四件事：

1. 派生量确实由 **Rust** 算出来（对照值只存在于测试里，作为 oracle）；
2. `ir_eval` 自己**不做任何算术**——它只写 IR、调 CLI、取读数；
3. 类型不成立（如有量纲输入进 `log/exp`）时报错而不是降级成 Python 计算；
4. 公式不在库里时报错并带上 CLI 的原始说明（`needs_backend` 语义，不补默认值）。
"""
from __future__ import annotations

import math
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_PARENT = os.path.dirname(os.path.dirname(HERE))
if PKG_PARENT not in sys.path:
    sys.path.insert(0, PKG_PARENT)

from atlas_runtime import ir_eval  # noqa: E402


def _entropy_oracle(probs):
    return -sum(p * math.log(p) for p in probs)


class IrEvalTest(unittest.TestCase):
    def test_slice_norm_comes_from_rust(self):
        value = ir_eval.evaluate("slice_norm", [("x", [3.0, 4.0], "scalar")])
        self.assertAlmostEqual(float(value), 5.0, places=9)

    def test_entropy_matches_oracle_and_binds_caliber_param(self):
        probs = [0.5, 0.25, 0.125, 0.125]
        value = ir_eval.evaluate("entropy", [("p", probs, "scalar"),
                                             ("floor", 1e-30, "scalar")])
        self.assertAlmostEqual(float(value), _entropy_oracle(probs), places=9)

    def test_dimensionful_input_is_rejected_not_rescued(self):
        """PY-6/PY-1：类型不成立必须失败；不允许在 Python 里"换算一下"接着算。"""
        with self.assertRaises(ir_eval.IrEvalError) as ctx:
            ir_eval.evaluate("entropy", [("p", [0.5, 0.5], "nat"), ("floor", 1e-30, "scalar")])
        self.assertIn("entropy", str(ctx.exception))

    def test_unknown_formula_reports_missing_not_zero(self):
        with self.assertRaises(ir_eval.IrEvalError):
            ir_eval.evaluate("no_such_formula_anywhere", [("x", [1.0], "scalar")])

    def test_duplicate_arg_names_are_refused(self):
        with self.assertRaises(ir_eval.IrEvalError):
            ir_eval.evaluate("slice_norm", [("x", [1.0], "scalar"), ("x", [2.0], "scalar")])

    def test_named_return_unit_comes_from_the_library(self):
        """具名产出单位（含无量纲标签）由库里声明，调用方不传也不会退成 scalar。"""
        import json as _json
        import os as _os
        import tempfile as _tempfile
        holder = _tempfile.mkdtemp(prefix="atlas-ir-eval-test-")
        doc = _os.path.join(holder, "doc.json")
        self.assertEqual(
            "nat", ir_eval.resolve_output_unit("softmax_entropy", [("logits", [1.0, 2.0], "scalar")]))
        self.assertEqual(
            "probability",
            ir_eval.resolve_output_unit("top1_hit", [("logits", [[1.0, 2.0]], "scalar"),
                                                     ("target", [1], "index")]))
        ir_eval.evaluate("softmax_entropy", [("logits", [1.0, 2.0], "scalar")], keep_doc=doc)
        built = _json.load(open(doc, encoding="utf-8"))
        self.assertEqual(built["nodes"][0]["outputs"][0]["identity"]["unit"], "nat",
                         "文档里写的必须是库里声明的单位")

    def test_unit_variable_binds_to_the_argument_unit(self):
        """`-> u` 这类单位变量：绑到实参带上来的单位，不猜、不默认 scalar。"""
        for unit in ("scalar", "count", "nll"):
            with self.subTest(unit=unit):
                self.assertEqual(unit, ir_eval.resolve_output_unit(
                    "l2_mean", [("x", [[1.0, 2.0]], unit)]))

    def test_conflicting_bindings_are_refused_rather_than_chosen(self):
        with self.assertRaises(ir_eval.IrEvalError) as ctx:
            ir_eval.resolve_output_unit("slice_diff",
                                        [("x", [1.0], "count"), ("y", [2.0], "seconds")])
        self.assertIn("多个不同单位", str(ctx.exception))

    def test_a_unit_expression_has_no_mechanical_answer(self):
        """`-> u*v`：乘除式没有唯一单位 ⇒ 要求显式声明；不静默挑一个。"""
        args = [("x", [1.0, 2.0], "count"), ("y", [3.0, 4.0], "count")]
        with self.assertRaises(ir_eval.IrEvalError) as ctx:
            ir_eval.resolve_output_unit("slice_dot", args)
        self.assertIn("单位表达式", str(ctx.exception))
        self.assertAlmostEqual(11.0, float(ir_eval.evaluate("slice_dot", args,
                                                           out_unit="count^2")), places=9)

    def test_arity_mismatch_is_refused_before_the_doc_is_built(self):
        with self.assertRaises(ir_eval.IrEvalError) as ctx:
            ir_eval.resolve_output_unit("l2_mean", [("x", [[1.0]], "scalar"),
                                                    ("extra", [1.0], "scalar")])
        self.assertIn("形参", str(ctx.exception))

    def test_batch_values_keeps_every_row(self):
        values = ir_eval.batch_values("slice_norm", [
            [("x", [3.0, 4.0], "scalar")],
            [("x", [0.0, 5.0], "scalar")],
        ])
        self.assertEqual(len(values), 2)
        self.assertAlmostEqual(values[0], 5.0, places=9)
        self.assertAlmostEqual(values[1], 5.0, places=9)

    def test_schema_id_comes_from_generated_contract(self):
        """契约 id 不在这里写死（PY-7）。"""
        from atlas_runtime.contract.generated import SCHEMA_IDS
        self.assertEqual(ir_eval.COMPUTATION_SCHEMA, SCHEMA_IDS["computation"])

    def test_module_contains_no_arithmetic(self):
        """通道本身不许夹带数学：没有 sqrt/log/求和/除法之类的运算实现。"""
        path = os.path.join(PKG_PARENT, "atlas_runtime", "ir_eval.py")
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        body = "\n".join(line for line in text.splitlines()
                         if not line.strip().startswith("#"))
        for token in ("math.sqrt", "np.sqrt", "torch.softmax", "def _sum", ".sum(",
                      "math.log", "logsumexp"):
            self.assertNotIn(token, body, "ir_eval 里出现了算术 %r" % token)
        # 只允许出现"取读数"级别的操作；不引入任何公式名分派（PY-4）。
        self.assertIsNone(re.search(r'formula\s*==\s*"', body),
                          "ir_eval 不得按公式名分派")


if __name__ == "__main__":
    unittest.main()
