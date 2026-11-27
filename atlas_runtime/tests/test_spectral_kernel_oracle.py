"""`eigvalsh` 内核（Jacobi）与三条谱量公式：与被测路径无关的第二份实现对齐。

引擎里新写的特征值内核**不会因为「跑通了」就有效**：旋转角取错一个符号不会报错，
只会静默交出错的谱，而错的谱会直接变成产物里的「主方向能量 / 谱参与比」。
所以这里的参照用 `numpy.linalg.eigvalsh`（LAPACK），并额外核一条可手算的 2×2。
另外两条反面是这条内核的边界：非方阵、以及**不对称**的输入必须点名拒 ——
把不对称矩阵悄悄对称化再算，等于换了一份读数。
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from atlas_runtime import ir_eval                                # noqa: E402

# 固定、可复算的一组对称载荷（Gram 形式，半正定）
MATRICES = [
    [[2.0, 1.0], [1.0, 2.0]],
    [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]],
    [[1.0, 0.2, 0.4, 0.1], [0.2, 1.0, 0.3, 0.5],
     [0.4, 0.3, 1.0, 0.2], [0.1, 0.5, 0.2, 1.0]],
]
EMBED_ROWS = [[1.0, 0.0, 0.5], [0.0, 2.0, 0.5], [1.0, 1.0, 0.0]]
FLOOR = 1e-12


class SpectralKernelOracleTest(unittest.TestCase):
    def test_spectrum_matches_lapack_point_by_point(self):
        for matrix in MATRICES:
            with self.subTest(size=len(matrix)):
                want = np.linalg.eigvalsh(np.asarray(matrix, dtype=np.float64))
                got = np.asarray(ir_eval.evaluate("spectrum", [("x", matrix, "scalar")]),
                                 dtype=np.float64)
                self.assertEqual(got.shape, want.shape, "谱的长度必须等于矩阵阶数")
                self.assertTrue(np.allclose(got, want, rtol=0, atol=1e-9),
                                "Rust %s 与 numpy %s 不一致" % (got.tolist(), want.tolist()))

    def test_two_by_two_case_is_hand_checkable(self):
        # [[2,1],[1,2]] 的谱是 1 与 3（特征向量 (1,±1)/√2），不需要参照库也能核。
        got = ir_eval.evaluate("spectrum", [("x", MATRICES[0], "scalar")])
        self.assertEqual([round(float(v), 9) for v in got], [1.0, 3.0])
        self.assertAlmostEqual(float(ir_eval.evaluate("principal_energy",
                                                     [("x", MATRICES[0], "scalar")])),
                               3.0, places=9)

    def test_principal_energy_and_participation_ratio_follow_the_definition(self):
        for matrix in MATRICES:
            with self.subTest(size=len(matrix)):
                eigen = np.linalg.eigvalsh(np.asarray(matrix, dtype=np.float64))
                self.assertAlmostEqual(
                    float(ir_eval.evaluate("principal_energy", [("x", matrix, "scalar")])),
                    float(eigen.max()), places=9)
                p = eigen / eigen.sum()
                want = float(np.exp(-np.sum(p * np.log(np.clip(p, FLOOR, 1.0)))))
                got = float(ir_eval.evaluate(
                    "spectral_participation_ratio",
                    [("x", matrix, "scalar"), ("floor", FLOOR, "scalar")]))
                self.assertLessEqual(abs(got - want), 1e-9 * max(1.0, abs(want)))
                # 参与比是具名标签 count（无量纲但可分辨），不是 scalar
                self.assertEqual(ir_eval.resolve_output_unit(
                    "spectral_participation_ratio",
                    [("x", matrix, "scalar"), ("floor", FLOOR, "scalar")]), "count")

    def test_non_square_and_asymmetric_inputs_are_refused_not_guessed(self):
        with self.assertRaises(ir_eval.IrEvalError):
            ir_eval.evaluate("spectrum", [("x", [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], "scalar")])
        skewed = [[4.0, 1.0, 0.0], [9.0, 3.0, 1.0], [0.0, 1.0, 2.0]]
        with self.assertRaises(ir_eval.IrEvalError) as ctx:
            ir_eval.evaluate("spectrum", [("x", skewed, "scalar")])
        self.assertIn("不对称", str(ctx.exception),
                      "不对称的输入必须点名拒，不取 (A+Aᵀ)/2 顶替")

    def test_the_tracked_template_computes_the_chain_it_claims(self):
        """`ir/probe_spectral_geometry.json`：Gram → 谱 → 参与比 / 主方向能量，一条链跑通。"""
        doc = os.path.join(ROOT, "ir", "probe_spectral_geometry.json")
        workdir = tempfile.mkdtemp(prefix="atlas-spectral-")
        out_path = os.path.join(workdir, "result.json")
        proc = subprocess.run([ir_eval.ATLAS_BIN, "compute", "run", doc, "--out", out_path],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, (proc.stdout + proc.stderr)[-400:])
        with open(out_path, encoding="utf-8") as handle:
            result = json.load(handle)
        values = {str(item["quantity"]): item for item in result["outputs"]}
        gram = np.asarray(EMBED_ROWS, dtype=np.float64)
        gram = gram.T @ gram                       # 沿样本轴缩并（公式 `gram` 的定义）
        eigen = np.linalg.eigvalsh(gram)
        p = eigen / eigen.sum()
        want_ratio = float(np.exp(-np.sum(p * np.log(np.clip(p, FLOOR, 1.0)))))
        self.assertEqual(values["spectral_values"]["status"], "ok", values["spectral_values"])
        got_spectrum = np.asarray(values["spectral_values"]["value"], dtype=np.float64)
        self.assertTrue(np.allclose(got_spectrum, eigen, rtol=0, atol=1e-9),
                        "%s vs %s" % (got_spectrum.tolist(), eigen.tolist()))
        self.assertAlmostEqual(float(values["principal_energy"]["value"]),
                               float(eigen.max()), places=9)
        self.assertAlmostEqual(float(values["spectral_participation_ratio"]["value"]),
                               want_ratio, places=9)
        # 盖章：三个定义三个摘要（谱量之间不能靠名字互认）
        digests = {name: str(values[name].get("meta", {}).get("estimator_digest") or "")
                   for name in ("spectral_values", "principal_energy",
                               "spectral_participation_ratio")}
        self.assertTrue(all(item.startswith("sha256:") for item in digests.values()), digests)
        self.assertEqual(len(set(digests.values())), 3, digests)




class SpectralOrderingReferenceTest(unittest.TestCase):
    """有序谱的名次类量（λ1−λ2、前二占比）：重根那一格才是这条内核存在的理由。

    `max(e)` 只给最大者；绕过排序的写法是「把最大值置零再取 max」，
    但 λ1 = λ2 时那种写法会**把所有相等值一起跳过**、取到 λ3 ⇒ 给出虚高的间隙（真间隙是 0）。
    下面用 [1, 5, 5] 这一份故意重根的谱把这件事钉住：间隙必须是 0，前二占比必须是 10/11。
    """

    def test_sorted_spectrum_is_the_ascending_spectrum_reversed(self):
        matrix = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 1.0]]
        want = sorted(np.linalg.eigvalsh(np.asarray(matrix)).tolist(), reverse=True)
        got = ir_eval.evaluate("sorted_spectrum", [("x", matrix, "scalar")])
        got = [round(float(v), 9) for v in got]
        self.assertEqual(got, [round(v, 9) for v in want])
        self.assertEqual(got, [5.0, 5.0, 1.0], "降序谱：重根要各占一个名次，不能被折叠成一个值")

    def test_spectral_gap_on_a_repeated_top_eigenvalue_is_zero(self):
        spectrum = [1.0, 5.0, 5.0]
        gap = float(ir_eval.evaluate("spectral_gap",
                                     [("e", spectrum, "scalar"),
                                      ("first", 0, "index"), ("second", 1, "index")]))
        self.assertAlmostEqual(gap, 0.0, places=12)
        # 同一份谱上，「把最大值置零再取 max」这条绕法给出的间隙是 4 —— 正是它必须被拒的理由。
        naive = max(spectrum) - max([v for v in spectrum if v != max(spectrum)])
        self.assertAlmostEqual(naive, 4.0, places=12)

    def test_top2_share_follows_the_ordered_spectrum(self):
        for spectrum in ([1.0, 5.0, 5.0], [0.5, 2.0, 3.0, 7.5], [2.0, 2.0, 2.0]):
            with self.subTest(spectrum=spectrum):
                arr = np.sort(np.asarray(spectrum))[::-1]
                want = float((arr[0] + arr[1]) / arr.sum())
                got = float(ir_eval.evaluate(
                    "top2_spectral_share",
                    [("e", spectrum, "scalar"), ("first", 0, "index"), ("second", 1, "index")]))
                self.assertLessEqual(abs(got - want), 1e-12 * max(1.0, abs(want)))
        # 份额是具名标签 share（与 count / scalar 互不相等），由公式声明给出
        self.assertEqual(ir_eval.resolve_output_unit(
            "top2_spectral_share",
            [("e", [1.0, 5.0, 5.0], "scalar"), ("first", 0, "index"), ("second", 1, "index")]),
            "share")

    def test_template_reports_the_ranked_quantities_with_their_own_identity(self):
        doc = os.path.join(ROOT, "ir", "probe_spectral_geometry.json")
        workdir = tempfile.mkdtemp(prefix="atlas-spectral-order-")
        out_path = os.path.join(workdir, "result.json")
        proc = subprocess.run([ir_eval.ATLAS_BIN, "compute", "run", doc, "--out", out_path],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, (proc.stdout + proc.stderr)[-400:])
        with open(out_path, encoding="utf-8") as handle:
            result = json.load(handle)
        values = {str(item["quantity"]): item for item in result["outputs"]}
        rows = np.asarray([[1.0, 0.0, 0.5], [0.0, 2.0, 0.5], [1.0, 1.0, 0.0]], dtype=np.float64)
        eigen = np.sort(np.linalg.eigvalsh(rows.T @ rows))[::-1]
        self.assertAlmostEqual(float(values["spectral_gap"]["value"]),
                               float(eigen[0] - eigen[1]), places=9)
        self.assertAlmostEqual(float(values["top2_spectral_share"]["value"]),
                               float((eigen[0] + eigen[1]) / eigen.sum()), places=9)
        digests = {name: str(values[name].get("meta", {}).get("estimator_digest") or "")
                   for name in ("spectral_values", "spectral_gap", "top2_spectral_share")}
        self.assertEqual(len(set(digests.values())), 3,
                         "三条不同的定义必须给出三个不同的摘要：%s" % digests)
if __name__ == "__main__":
    unittest.main()
