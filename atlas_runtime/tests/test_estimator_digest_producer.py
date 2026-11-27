"""生产者盖章：读数的口径要带**定义摘要**，比较链路才不必退化成「估计器名字相等」。

设计 §2.3 把估计器的身份定为定义的内容摘要，名字只作展示；判定规则住在
`atlas_core::definition::estimator_admission`，摘要在 wire 上的载体是
`caliber.extra["estimator_digest"]`。这里守生产者的那一半：

1. 摘要**只有一条来源** —— `atlas formula list --json` 的 `digest`（Rust 规范化算出来的），
   Python 不算哈希；本文件逐条核对登记表里每条量拿到的值就是那条公式清单里的值。
2. 说不出定义就不盖章：没有指名公式的量抛错，不返回空串、也不退回名字。
3. 「同名不同义」必须看得见：两份口径 estimator 名字相同而摘要不同 ⇒ 聚合成一个数之前先点名。
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from atlas_runtime import ir_eval                                # noqa: E402
from atlas_runtime import jobs as JOBS                             # noqa: E402
from atlas_runtime import measure as MEASURE                       # noqa: E402
from atlas_runtime.contract import ESTIMATOR_DIGEST_KEY, Caliber   # noqa: E402

EXECUTOR_QUANTITIES = ("rms_norm", "l2_norm", "mean_abs", "effective_rank",
                       "output_entropy", "logit_entropy", "top1_hit", "nll")


def caliber(estimator: str, digest: str = "") -> Caliber:
    extra = {ESTIMATOR_DIGEST_KEY: digest} if digest else {}
    return Caliber(estimator=estimator, rowset="fixture 1 行", n=1,
                   aggregation="none", scope="n/a", extra=extra)


class EstimatorDigestSourceTest(unittest.TestCase):
    def test_every_registered_quantity_resolves_to_the_library_digest(self):
        signatures = ir_eval.formula_signatures()
        for computes in EXECUTOR_QUANTITIES:
            with self.subTest(computes=computes):
                formula = MEASURE.REGISTRY.describe(computes)["formula"]
                want = str(signatures[formula]["digest"])
                self.assertTrue(want.startswith("sha256:"), "%s 没发布摘要" % formula)
                self.assertEqual(MEASURE.estimator_digest(computes), want)

    def test_different_definitions_get_different_digests(self):
        # 摘要若指的是名字，这两条就会相等 —— 而它们是两个不同的数（L2 折叠不同）。
        left = MEASURE.estimator_digest("rms_norm")
        right = MEASURE.estimator_digest("mean_abs")
        self.assertNotEqual(left, right)

    def test_an_unregistered_quantity_raises_instead_of_returning_a_placeholder(self):
        with self.assertRaises(ValueError):
            MEASURE.estimator_digest("no_such_quantity")

    def test_the_digest_key_is_the_contract_vocabulary_rust_reads(self):
        # 键名写错就是「没盖章」：Rust 只认 `definition.rs` 里那个常量。
        self.assertEqual(ESTIMATOR_DIGEST_KEY, "estimator_digest")


class CaliberStampTest(unittest.TestCase):
    def test_stamp_writes_the_digest_without_touching_the_original(self):
        base = caliber("atlas_runtime.measure.rms_norm")
        digest = MEASURE.estimator_digest("rms_norm")
        stamped = base.with_estimator_digest(digest)
        self.assertEqual(stamped.extra[ESTIMATOR_DIGEST_KEY], digest)
        self.assertEqual(base.extra, {}, "原对象不该被改写")
        for field in ("estimator", "rowset", "n", "aggregation", "scope"):
            self.assertEqual(getattr(stamped, field), getattr(base, field))

    def test_a_value_that_is_not_a_digest_is_refused(self):
        # 空串在 Rust 侧等于「没有摘要」，与「生产者忘了盖章」在产物里长得一样 ⇒ 不接受。
        with self.assertRaises(ValueError):
            caliber("e").with_estimator_digest("")
        with self.assertRaises(ValueError):
            caliber("e").with_estimator_digest("rms_norm")


class MergedCaliberDigestTest(unittest.TestCase):
    """同名不同义（摘要不同）必须在合成之前被点名。"""

    def merge(self, declared):
        metas = {}
        merged = JOBS.Aggregator._merged_caliber("k", declared, metas)
        return merged, metas

    def test_same_name_with_different_definitions_is_recorded_as_drift(self):
        first = caliber("atlas_runtime.measure", MEASURE.estimator_digest("rms_norm"))
        other = caliber("atlas_runtime.measure", MEASURE.estimator_digest("mean_abs"))
        _merged, metas = self.merge([first, other])
        drift = metas.get("caliber_drift") or []
        self.assertTrue(any("estimator_digest" in item for item in drift),
                        "同名不同义被静默合成一个数：%s" % drift)

    def test_the_same_definition_stamped_twice_is_not_drift(self):
        digest = MEASURE.estimator_digest("rms_norm")
        _merged, metas = self.merge([caliber("atlas_runtime.measure", digest),
                                     caliber("atlas_runtime.measure", digest)])
        self.assertNotIn("caliber_drift", metas)

    def test_unstamped_calibers_are_left_unstamped(self):
        merged, metas = self.merge([caliber("atlas_runtime.measure"),
                                    caliber("atlas_runtime.measure")])
        self.assertNotIn(ESTIMATOR_DIGEST_KEY, merged.extra)
        self.assertNotIn("caliber_drift", metas)


if __name__ == "__main__":
    unittest.main()
