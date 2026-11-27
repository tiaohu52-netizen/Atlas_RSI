"""执行器点名的每个量：IR 引用必须**指得到库里的公式**，折叠结果必须对得上独立参照。

这里守三件事：

1. `atlas_runtime/measure.py` 的契约表原来是散文（「mean(norm(x, feature) …)」），
   名字对不对没人能查 —— IR 引用就成了装饰，「这条量的 L2 到底有没有实现」不可见。
   现在 `formula` 列必须是 `atlas formula list` 里真实存在的名字，本文件逐条核对。
2. 折叠搬到 Rust 之后，**不能只测「跑通了」**：同一条数学要有第二份独立实现来对。
   下面的参照用 numpy 从定义写（`mean_abs` / 行范数均值 / RMS / 行熵均值 / exp(H) 均值 /
   softmax 熵 / 逐位置 NLL 均值 / top-1 命中率），与被测路径（Rust 公式引擎）不是同一份实现。
3. 每条量的**产出单位取自契约表**，不在这抄一份、也不让调用方一律猜 `scalar`：带着这个单位
   建 IR 文档过 Rust 的图闸（`crates/atlas-compute/src/graph.rs` 的 `graph.unit_equality`
   按单位标签核对输出端口，不做隐式换算），表与公式声明不一致就当场失败。
   Python 侧不解释单位 —— 解释一次就是第二份标准。
"""
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from atlas_runtime import ir_eval                               # noqa: E402
from atlas_runtime import measure as MEASURE                    # noqa: E402

FLOOR = 1e-12
# 一个固定、可手核的激活块：两行三列，含负值与非整值。
ACTIVATION = [[1.0, -2.0, 0.5], [-0.25, 3.0, -1.0]]


def _row_shannon_prob(prob: np.ndarray) -> float:
    """一行的香农熵（自然对数，clamp 下限与公式声明同一条口径）。"""
    return float(-np.sum(prob * np.log(np.clip(prob, FLOOR, 1.0))))


def _softmax(row) -> np.ndarray:
    values = np.asarray(row, dtype=np.float64)
    exponent = np.exp(values - float(np.max(values)))
    return exponent / float(np.sum(exponent))


def _unit_by_formula() -> dict:
    """公式名 ⇒ 契约表声明的产出单位（单位只有一个来源：契约表）。"""
    return {meta["formula"]: meta["returns"]
            for meta in (MEASURE.REGISTRY.describe(name) for name in MEASURE.REGISTRY.names())}


def _oracle_cases():
    """每条分发公式 + 一份从定义写的 numpy 参照；实参按公式声明的顺序、各带单位。"""
    x = np.array(ACTIVATION, dtype=np.float64)
    cases = [
        ("mean_abs", [("x", ACTIVATION, "scalar")],
         float(np.abs(x).mean())),
        ("l2_mean", [("x", ACTIVATION, "scalar")],
         float(np.mean([float(np.linalg.norm(row)) for row in x]))),
        ("rms", [("x", ACTIVATION, "scalar")],
         float(math.sqrt(float(np.mean(x * x))))),
        ("output_entropy", [("x", ACTIVATION, "scalar"), ("floor", FLOOR, "scalar")],
         float(np.mean([_row_shannon_prob(np.abs(row) / np.abs(row).sum()) for row in x]))),
        ("coordinate_energy_effective_count",
         [("x", ACTIVATION, "scalar"), ("floor", FLOOR, "scalar")],
         float(np.mean([math.exp(_row_shannon_prob((row * row) / (row * row).sum()))
                        for row in x]))),
        # 执行器声明的 `logit_entropy` 现在是**逐位置熵的均值**（`softmax_entropy_mean`）：
        # 参照按定义另写一份 —— 每行 softmax 求 -Σp·log p，再对行取均值。
        # 单行的 `softmax_entropy` 仍由 `ir/probe_readout_entropy.json` 那条实例路径覆盖，
        # 它的数值在这份参照里是逐行的中间量，不是没人验的公式。
        ("softmax_entropy_mean", [("x", ACTIVATION, "scalar")],
         float(np.mean([_row_shannon_prob(_softmax(row)) for row in x]))),
        ("nll_mean", [("logits", ACTIVATION, "scalar"), ("target", [2, 0], "index")],
         float(np.mean([-math.log(_softmax(row)[index]) for row, index in zip(x, [2, 0])]))),
    ]
    # top1_hit：命中率按定义数 —— 第一行故意给一个错的 target。
    targets = [int(np.argmax(row)) for row in x]
    targets[0] = 1 - targets[0]
    cases.append(("top1_hit",
                  [("logits", ACTIVATION, "scalar"), ("target", targets, "index")],
                  float(np.mean([1.0 if int(np.argmax(row)) == want else 0.0
                                 for row, want in zip(x, targets)]))))
    return cases


class MeasureFormulaReferenceTest(unittest.TestCase):
    def test_the_closed_quantities_now_bind_to_real_formulas(self):
        # 这些量过去只有散文描述（或干脆 needs_formula），现在都落在分发的公式上。
        expected = {
            "mean_abs": "mean_abs",
            "l2_norm": "l2_mean",
            "rms_norm": "rms",
            "output_entropy": "output_entropy",
            "effective_rank": "coordinate_energy_effective_count",
            "logit_entropy": "softmax_entropy_mean",
            "nll": "nll_mean",
            "top1_hit": "top1_hit",
        }
        signatures = ir_eval.formula_signatures()
        for computes, formula in expected.items():
            with self.subTest(computes=computes):
                meta = MEASURE.REGISTRY.describe(computes)
                self.assertEqual(meta["formula"], formula)
                self.assertIn(formula, signatures)
                self.assertEqual(meta["needs_formula"], "")
                self.assertNotEqual(meta["returns"], "", "%s 没有声明产出单位" % computes)

    def test_no_registered_quantity_is_left_without_a_formula(self):
        """登记表里不允许再有空引用：每条量都要落到库里的公式、写明产出单位，
        而且这条公式在本文件里真的带着表里的单位过了一次闸 —— 引用不是装饰。"""
        signatures = ir_eval.formula_signatures()
        exercised = {formula for formula, _args, _want in _oracle_cases()}
        unclosed = []
        for name in MEASURE.REGISTRY.names():
            meta = MEASURE.REGISTRY.describe(name)
            cited = str(meta.get("formula") or "")
            needs = str(meta.get("needs_formula") or "")
            returns = str(meta.get("returns") or "")
            if needs or cited not in signatures or not returns:
                unclosed.append("%s（formula=%r returns=%r needs_formula=%r）"
                                % (name, cited, returns, needs))
            elif cited not in exercised:
                unclosed.append("%s 的公式 %r 没有在这份参照里过闸" % (name, cited))
        self.assertEqual(unclosed, [], "执行器仍欠 IR 公式：%s" % unclosed)

    def test_the_folds_match_an_independent_numpy_reference(self):
        unit_by_formula = _unit_by_formula()
        signatures = ir_eval.formula_signatures()
        for formula, args, want in _oracle_cases():
            with self.subTest(formula=formula):
                self.assertIn(formula, unit_by_formula, "%s 不在契约表里" % formula)
                self.assertEqual(len(signatures[formula]["params"]), len(args),
                                 "%s：实参个数与公式声明不一致" % formula)
                # 契约表的单位与库里的声明必须是同一句话：这里让 ir_eval 自己按库里声明解析，
                # 再与表对一遍（表写错就不再是「装饰」，而是当场不一致）。
                self.assertEqual(unit_by_formula[formula], ir_eval.resolve_output_unit(formula, args),
                                 "%s：契约表与公式声明的单位不一致" % formula)
                got = float(ir_eval.evaluate(formula, args))
                self.assertLessEqual(abs(got - want), 1e-9 * max(1.0, abs(want)),
                                     "%s：Rust %.15f 与独立参照 %.15f 不一致" % (formula, got, want))

    def test_a_unit_the_formula_does_not_declare_is_refused_by_the_rust_gate(self):
        """产出单位不是装饰：把 `top1_hit` 的身份写成 `scalar`，Rust 图闸直接拒。

        命中率是 `count_true(...)/size(...)`，公式声明的产出单位是 `share`；
        `share` 与 `scalar` 同是无量纲族但**不做隐式换算** —— 这条负例钉死「调用方猜单位」。
        """
        with self.assertRaises(ir_eval.IrEvalError):
            ir_eval.evaluate("top1_hit",
                             [("logits", ACTIVATION, "scalar"), ("target", [2, 0], "index")],
                             out_unit="scalar")

    def test_an_array_floor_is_rejected_rather_than_flattened(self):
        """`floor` 声明是标量口径：给它一个数组必须被类型闸拒掉，不靠展平蒙过去。"""
        with self.assertRaises(ir_eval.IrEvalError):
            ir_eval.evaluate("output_entropy",
                             [("x", ACTIVATION, "scalar"), ("floor", [FLOOR], "scalar")])




class MaskedFoldReferenceTest(unittest.TestCase):
    """掩码折叠（`masked_mean` / `masked_nll_mean`）由新分发的公式产出，参照按定义另写一份。

    这两条公式是为了收 `ir/probe_masked_means.json` 与 `ir/probe_readout_nll.json` 的
    `needs_formula` 而加的：障碍不在语言，在分母的单位 —— 除掉 `count_true(keep)` 的 `count`
    拿不回原单位，而 `sum(x .* keep) / sum(keep)` 里掩码自带的 `flag` 单位分子分母相消。
    「公式加出来了」不等于「算的是掩码均值」，所以这里用 numpy 从定义写参照，
    并且**同时**断言带掩码与不带掩码的两个数不同 —— 掩码被忽略时后者会露出来。
    """

    def test_masked_mean_averages_only_the_kept_positions(self):
        x = [0.3, 1.2, 0.0]
        keep = [1, 1, 0]
        want = float(np.mean(np.array(x)[:2]))
        got = float(ir_eval.evaluate("masked_mean",
                                     [("x", x, "scalar"), ("keep", keep, "flag")]))
        self.assertLessEqual(abs(got - want), 1e-12 * max(1.0, abs(want)))
        self.assertGreater(abs(got - float(np.mean(x))), 0.2,
                           "与全位置平均分不开 ⇒ 掩码没生效（这条断言就是防这个）")

    def test_masked_nll_mean_matches_a_from_definition_reference(self):
        logits = [[2.0, 1.0, 0.0], [0.0, 2.0, 1.0]]
        target = [0, 0]
        keep = [1, 0]

        def per_position(row, chosen):
            shifted = np.asarray(row, dtype=np.float64) - max(row)
            return float(np.log(np.exp(shifted).sum()) + max(row) - row[chosen])

        want = float(np.mean([per_position(row, chosen)
                              for row, chosen, k in zip(logits, target, keep) if k]))
        got = float(ir_eval.evaluate(
            "masked_nll_mean",
            [("logits", logits, "scalar"), ("target", target, "index"),
             ("keep", keep, "flag")]))
        self.assertLessEqual(abs(got - want), 1e-12 * max(1.0, abs(want)))
        unmasked = float(np.mean([per_position(row, chosen)
                                  for row, chosen in zip(logits, target)]))
        self.assertGreater(abs(got - unmasked), 0.5,
                           "带掩码与全位置平均应当是两个数：%r vs %r" % (got, unmasked))

    def test_the_unit_of_a_masked_fold_is_the_payload_unit_not_a_ratio(self):
        # `masked_mean<u>(x: u[], keep: flag[]) -> u`：单位跟着载荷走，`flag` 相消。
        # 载荷换成 `count` 时结果仍是 `count`（若分母除掉的是 `count`，这里就会变成无量纲）。
        signatures = ir_eval.formula_signatures()
        self.assertEqual(signatures["masked_mean"]["ret"], "u")
        self.assertEqual(signatures["masked_mean"]["ret_form"]["kind"], "var")
        got = float(ir_eval.evaluate("masked_mean",
                                     [("x", [2.0, 4.0, 9.0], "count"),
                                      ("keep", [1, 1, 0], "flag")]))
        self.assertAlmostEqual(got, 3.0, places=12)

    def test_a_template_that_claims_a_mask_actually_applies_it(self):
        """`ir/probe_readout_nll.json` 标题说按评测位置取均值 ⇒ 就跑这份文档，用参照核对。"""
        doc = os.path.join(ROOT, "ir", "probe_readout_nll.json")
        workdir = tempfile.mkdtemp(prefix="atlas-masked-nll-")
        out_path = os.path.join(workdir, "result.json")
        proc = subprocess.run([ir_eval.ATLAS_BIN, "compute", "run", doc, "--out", out_path],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, (proc.stderr or proc.stdout)[:400])
        with open(out_path, encoding="utf-8") as handle:
            result = json.load(handle)
        values = {str(item["quantity"]): item for item in result["outputs"]}
        masked = float(values["masked_nll_mean"]["value"])
        full = float(values["nll_mean"]["value"])
        self.assertGreater(abs(masked - full), 0.5, "模板里掩码没起作用：两者相等")
        self.assertLessEqual(abs(masked - 0.40760596444438046), 1e-12)
        # 盖章：三个不同的定义给出三个不同的摘要（同一条数学才是同一个身份）。
        digests = {name: str(values[name].get("meta", {}).get("estimator_digest") or "")
                   for name in ("nll", "nll_mean", "masked_nll_mean")}
        self.assertTrue(all(item.startswith("sha256:") for item in digests.values()), digests)
        self.assertEqual(len(set(digests.values())), 3, digests)


class AxisReductionReferenceTest(unittest.TestCase):
    """三条「以为要 map-over-axis」的量：嵌套具名轴归约 / 就地展开就能写，参照按定义另给一份。

    加这三条的缘起与 `masked_mean` 同一类：缺口记录说是语言缺能力，实测是当初没把归约写成两次
    （`mean(mean(c, col), row)`）或没把逐行公式沿轴展开（`softmax_entropy_mean`）。
    参照与被测路径不是同一份实现：这里用 numpy 的 `mean` 与显式 softmax。
    """

    LOGITS = [[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.5, 0.5, 3.0]]

    def _row_entropy(self, row):
        shifted = np.exp(np.asarray(row, dtype=np.float64) - max(row))
        prob = shifted / shifted.sum()
        return float(-np.sum(prob * np.log(prob)))

    def test_mean_over_axes_equals_the_flat_mean(self):
        c = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        want = float(np.mean(np.asarray(c)))
        got = float(ir_eval.evaluate("mean_over_axes", [("c", c, "scalar")]))
        self.assertAlmostEqual(got, want, places=12)

    def test_softmax_entropy_mean_equals_the_mean_of_row_entropies(self):
        want = float(np.mean([self._row_entropy(row) for row in self.LOGITS]))
        got = float(ir_eval.evaluate("softmax_entropy_mean", [("x", self.LOGITS, "scalar")]))
        self.assertLessEqual(abs(got - want), 1e-9 * max(1.0, abs(want)))
        # 具名标签：这条量的产出单位由声明给出（`nat`），不是无量纲的 `scalar`。
        self.assertEqual(ir_eval.resolve_output_unit(
            "softmax_entropy_mean", [("x", self.LOGITS, "scalar")]), "nat")

    def test_head_mean_reduces_only_the_named_axis(self):
        a = [[[0.1, 0.3], [0.5, 0.7]], [[0.2, 0.4], [0.6, 0.8]]]
        want = np.asarray(a, dtype=np.float64).mean(axis=2)
        got = ir_eval.evaluate("head_mean", [("a", a, "scalar")])
        got_array = np.asarray(got, dtype=np.float64)
        self.assertEqual(got_array.shape, want.shape, "头均值必须仍是 [query, key] 载荷，不是标量")
        self.assertTrue(np.allclose(got_array, want, rtol=1e-12, atol=1e-12),
                        "Rust %s 与独立参照 %s 不一致" % (got_array.tolist(), want.tolist()))


class AttentionEntropyReferenceTest(unittest.TestCase):
    """`attn_entropy_mean`（注意力分布的熵沿 query 取均值）对 numpy 独立参照，跑的是 tracked 模板。

    为什么写这条：`attn_flow.py` 原来把 `entropy` 挂在 `needs_formula` 上，理由是
    「atlas.attn 之后 softmax_entropy 逐行再均值」需要公式**复合**。复合确实还缺轴名改名
    （`attn` 产出 `[query, key]`，`softmax_entropy_mean` 声明 `pos/vocab`），
    但把 `attn` 的两步就地展开成一条公式就够了 —— 数学逐字相同，用的还是同一批分发原语。
    参照在这里按定义另写：`scores = q · kᵀ · scale`，沿 key 做 softmax 取香农熵，再沿 query 取均值。
    """

    def _run_template(self):
        doc = os.path.join(ROOT, "ir", "head_attention.json")
        workdir = tempfile.mkdtemp(prefix="atlas-attn-entropy-")
        out_path = os.path.join(workdir, "result.json")
        proc = subprocess.run([ir_eval.ATLAS_BIN, "compute", "run", doc, "--out", out_path],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, (proc.stdout + proc.stderr)[-400:])
        with open(out_path, encoding="utf-8") as handle:
            result = json.load(handle)
        return {str(item["quantity"]): item for item in result["outputs"]}

    def test_the_template_matches_a_numpy_reference_and_the_mask_matters(self):
        inputs = json.load(io.open(os.path.join(ROOT, "ir", "head_attention.json"),
                                   encoding="utf-8"))["inputs"]
        by_id = {str(item["id"]): item for item in inputs}
        q = np.asarray(by_id["readout.q_rows"]["value"], dtype=np.float64)
        k = np.asarray(by_id["readout.k_rows"]["value"], dtype=np.float64)
        scale = float(by_id["caliber.attn.scale"]["value"])
        scores = q @ k.T * scale
        rows = []
        for row in scores:
            shifted = np.exp(row - row.max())
            prob = shifted / shifted.sum()
            rows.append(-float(np.sum(prob * np.log(prob))))
        want = float(np.mean(rows))
        got = self._run_template()
        mean_item = got["attention_entropy_mean"]
        self.assertEqual(mean_item["status"], "ok", mean_item)
        self.assertLessEqual(abs(float(mean_item["value"]) - want), 1e-12 * max(1.0, abs(want)))
        # 模板里两行的分数间隔故意不同（0.5 与 2.0）⇒ 逐行熵不同，均值不等于任一行的熵。
        # 分辨不出这一点，就意味着「沿 query 取均值」这件事没有真的发生。
        self.assertGreater(abs(rows[0] - want), 0.02,
                           "模板的两行熵一样，测不出均值：%s" % (rows,))
        self.assertGreater(abs(float(mean_item["value"]) - rows[0]), 0.02,
                           "结果等于第一行的熵 ⇒ 均值没生效")
        self.assertGreater(abs(float(mean_item["value"]) - rows[-1]), 0.02,
                           "结果等于最后一行的熵 ⇒ 均值没生效")

    def test_the_aggregate_and_the_row_instance_are_different_definitions(self):
        got = self._run_template()
        digests = {name: str(got[name].get("meta", {}).get("estimator_digest") or "")
                   for name in ("attention_entropy_mean", "attention_entropy_row")}
        self.assertTrue(all(item.startswith("sha256:") for item in digests.values()), digests)
        self.assertNotEqual(digests["attention_entropy_mean"], digests["attention_entropy_row"],
                            "均值与单行实例是两个不同的定义，摘要必须区分得开")


class GroupAndDistanceReferenceTest(unittest.TestCase):
    """按值分组、沿一轴归约、距离加权三类量：参照按定义另写一份，并跑 tracked 模板。

    这三类的缺口记录都写着「需要新的语言能力的复合公式」（group-by / rank≥2 带轴归约 /
    attn + contract），实测都不需要：分组 = 与标签比较产生的 flag 载荷上的掩码均值，
    沿一轴归约 = `mean(x, row)`，距离加权 = 图上把 `atlas.attn` 的**节点输出**接给下一条公式。
    份额那条还有一个单位陷阱：`sum(x .* flag) / sum(x)` 留在 `flag` 上，不是 `share` ⇒
    分子必须用 `where(...)`（与 x 同单位），这条差异图闸会当真（具名标签不做隐式换算）。
    """

    @staticmethod
    def _run_doc(name):
        doc = os.path.join(ROOT, "ir", name)
        workdir = tempfile.mkdtemp(prefix="atlas-group-")
        out_path = os.path.join(workdir, "result.json")
        proc = subprocess.run([ir_eval.ATLAS_BIN, "compute", "run", doc, "--out", out_path],
                              capture_output=True, text=True)
        assert proc.returncode == 0, (proc.stdout + proc.stderr)[-400:]
        with open(out_path, encoding="utf-8") as handle:
            result = json.load(handle)
        return {str(item["quantity"]): item for item in result["outputs"]}, doc

    def test_segment_mean_averages_the_positions_carrying_the_label(self):
        x = [0.3, 1.2, 0.0]
        label = [1, 2, 1]
        want = float(np.mean([v for v, l in zip(x, label) if l == 1]))
        got = float(ir_eval.evaluate("segment_mean",
                                     [("x", x, "scalar"), ("label", label, "index"),
                                      ("segment", 1, "index")]))
        self.assertAlmostEqual(got, want, places=12)
        self.assertAlmostEqual(got, 0.15, places=12)
        # 取另一段就是另一个数：`segment` 是运行时的值，不是写死的常数
        other = float(ir_eval.evaluate("segment_mean",
                                       [("x", x, "scalar"), ("label", label, "index"),
                                        ("segment", 2, "index")]))
        self.assertAlmostEqual(other, 1.2, places=12)

    def test_segment_share_is_a_share_not_a_flag_carrying_ratio(self):
        x = [1.0, 2.0, 3.0, 4.0]
        label = [1, 1, 2, 2]
        want = float(np.sum([v for v, l in zip(x, label) if l == 2]) / np.sum(x))
        formula_args = [("x", x, "scalar"), ("label", label, "index"), ("segment", 2, "index")]
        self.assertEqual(ir_eval.resolve_output_unit("segment_share", formula_args), "share",
                         "份额的产出单位是具名标签 share，不是 scalar 也不是 flag")
        got = float(ir_eval.evaluate("segment_share", formula_args))
        self.assertAlmostEqual(got, want, places=12)

    def test_row_mean_reduces_only_the_named_axis(self):
        c = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        want = np.asarray(c, dtype=np.float64).mean(axis=0)
        got = np.asarray(ir_eval.evaluate("row_mean", [("x", c, "scalar")]), dtype=np.float64)
        self.assertEqual(got.shape, want.shape)
        self.assertTrue(np.allclose(got, want, rtol=1e-12, atol=1e-12),
                        "Rust %s 与参照 %s 不一致" % (got.tolist(), want.tolist()))

    def test_distance_weighted_read_and_local_mass_match_the_definitions(self):
        p = [[0.6, 0.4], [0.2, 0.8]]
        distance = [[1.0, 2.0], [1.0, 2.0]]
        arr_p = np.asarray(p)
        arr_d = np.asarray(distance)
        reach = float(np.mean(np.sum(arr_p * arr_d, axis=1)))
        got_reach = float(ir_eval.evaluate("attn_distance_mean",
                                          [("p", p, "scalar"), ("distance", distance, "scalar")]))
        self.assertAlmostEqual(got_reach, reach, places=12)
        local = float(np.mean(np.sum(np.where(arr_d <= 1.5, arr_p, 0.0), axis=1)))
        got_local = float(ir_eval.evaluate("attn_mass_within",
                                          [("p", p, "scalar"), ("distance", distance, "scalar"),
                                           ("limit", 1.5, "scalar")]))
        self.assertAlmostEqual(got_local, local, places=12)
        self.assertGreater(got_reach - got_local, 0.5, "阈值内的质量应明显小于按距离加权")

    def test_templates_apply_the_formulas_they_name(self):
        """三份模板声称做了分组/逐列/距离加权 ⇒ 逐份跑出来与参照对。"""
        got, doc = self._run_doc("probe_masked_means.json")
        self.assertAlmostEqual(float(got["segment_mean"]["value"]), 0.15, places=12)
        self.assertAlmostEqual(float(got["masked_mean"]["value"]), 0.75, places=12,
                              msg="同一份读数下，掩码均值与段均值必须是两个数")

        got, doc = self._run_doc("probe_cosine_matrix.json")
        inputs = {str(i["id"]): i for i in json.load(io.open(doc, encoding="utf-8"))["inputs"]}
        x = np.asarray(inputs["readout.x_rows"]["value"], dtype=np.float64)
        y = np.asarray(inputs["readout.y_rows"]["value"], dtype=np.float64)
        matrix = (x / np.linalg.norm(x, axis=1, keepdims=True)) @ \
                 (y / np.linalg.norm(y, axis=1, keepdims=True)).T
        row_mean = np.asarray(got["cosine_row_mean"]["value"], dtype=np.float64)
        self.assertTrue(np.allclose(row_mean, matrix.mean(axis=0), rtol=1e-12, atol=1e-12),
                        "%s vs %s" % (row_mean.tolist(), matrix.mean(axis=0).tolist()))
        self.assertGreater(len(row_mean), 1, "逐列均值必须是向量，不是被再折一次的标量")
        self.assertAlmostEqual(float(got["cosine_mean"]["value"]), float(matrix.mean()), places=12)

        got, doc = self._run_doc("head_attention.json")
        inputs = {str(i["id"]): i for i in json.load(io.open(doc, encoding="utf-8"))["inputs"]}
        q = np.asarray(inputs["readout.q_rows"]["value"], dtype=np.float64)
        k = np.asarray(inputs["readout.k_rows"]["value"], dtype=np.float64)
        scale = float(inputs["caliber.attn.scale"]["value"])
        dist = np.asarray(inputs["readout.key_distances"]["value"], dtype=np.float64)
        scores = q @ k.T * scale
        shifted = np.exp(scores - scores.max(axis=1, keepdims=True))
        prob = shifted / shifted.sum(axis=1, keepdims=True)
        reach = float(np.mean(np.sum(prob * dist, axis=1)))
        local = float(np.mean(np.sum(np.where(dist <= 1.5, prob, 0.0), axis=1)))
        self.assertAlmostEqual(float(got["attention_distance_mean"]["value"]), reach, places=12)
        self.assertAlmostEqual(float(got["attention_local_mass"]["value"]), local, places=12)
if __name__ == "__main__":
    unittest.main()
