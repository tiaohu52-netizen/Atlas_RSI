"""口径与轴的必填面：Python 不再替产物补 Rust 会拒收的字段。

Rust 的 `Caliber`（`crates/atlas-core/src/bundle.rs`）五个字段都没有 `serde(default)`，
`Axis` 的 `name` / `labels` 也一样。Python 侧原来给它们写了缺省（`n=0`、`estimator="?"`、
`labels=[]`），于是同一份缺字段的东西在两边表现不同：交给 `atlas` 是拒收，留在 Python 里
却变成一个「量过 0 行、估计器名叫 ?、标签为空」的既成事实 —— 下游的比较与判据读到的就是它。
本文件钉住收口后的行为：**缺声明就在构造期/解码期报错，不产出看起来像数的东西。**
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from atlas_runtime.contract import Axis, Bundle, Caliber   # noqa: E402
from atlas_runtime.jobs import Aggregator                  # noqa: E402

FULL = {"estimator": "atlas_runtime.test", "rowset": "rows_3", "n": 3,
        "aggregation": "mean_over_rows", "scope": "n/a"}


def _caliber(**over):
    raw = dict(FULL)
    raw.update(over)
    return Caliber(**raw)


class CaliberIsRequiredOnTheWire(unittest.TestCase):
    def test_missing_fields_are_named_not_filled(self):
        """逐个缺字段 ⇒ 报错并点名缺的是哪个（`n` 不许读成 0，`?` 不许当成估计器）。"""
        for key in sorted(FULL):
            with self.subTest(missing=key):
                raw = {name: value for name, value in FULL.items() if name != key}
                with self.assertRaises(ValueError) as caught:
                    Caliber.from_dict(raw)
                self.assertIn(key, str(caught.exception))

    def test_extra_stays_optional_because_rust_says_so(self):
        """`extra` 在 Rust 侧是 `#[serde(default)]`：缺它合法，补成空映射不是编造事实。"""
        self.assertEqual(Caliber.from_dict(FULL).extra, {})

    def test_a_declared_caliber_round_trips(self):
        again = Caliber.from_dict(_caliber().to_dict())
        self.assertEqual(again, _caliber())

    def test_construction_without_a_declaration_fails_at_construction(self):
        for kwargs in ({}, {"estimator": "e", "rowset": "r"}, {"estimator": "e"}):
            with self.subTest(kwargs=sorted(kwargs)):
                with self.assertRaises(TypeError):
                    Caliber(**kwargs)

    def test_a_bundle_cannot_be_built_without_any_caliber(self):
        with self.assertRaises(TypeError):
            Bundle(key="readout.hit", value=np.zeros(2))


class AxisIsRequiredOnTheWire(unittest.TestCase):
    def test_axis_name_and_labels_are_both_required(self):
        with self.assertRaises(ValueError):
            Axis.from_dict({"name": "layer"})
        with self.assertRaises(ValueError):
            Axis.from_dict({"labels": [0, 1]})
        self.assertEqual(Axis.from_dict({"name": "layer", "labels": [0, 1]}),
                         Axis(name="layer", labels=[0, 1]))


class AggregatorCarriesDeclaredCalibers(unittest.TestCase):
    def _bundle(self, key, values, caliber, meta=None):
        return Bundle(key=key, value=np.asarray(values, dtype=np.float64), kind="vector",
                      axes={"row": Axis("row", list(range(len(values))))},
                      caliber=caliber, unit="scalar", meta=meta or {})

    def test_merged_caliber_is_declared_not_invented(self):
        """两份声明各 n=3 的读数合成一份 ⇒ 身份照第一份声明，`n` 是加起来的行数。"""
        agg = Aggregator()
        agg.add(self._bundle("readout.hit", [1.0, 2.0], _caliber(n=3)))
        agg.add(self._bundle("readout.hit", [3.0, 4.0], _caliber(n=4)))
        out = {b.key: b for b in agg.finalize()}
        cal = out["readout.hit"].caliber
        self.assertEqual(cal.estimator, FULL["estimator"])
        self.assertEqual(cal.rowset, FULL["rowset"])
        self.assertEqual(cal.aggregation, FULL["aggregation"])
        self.assertEqual(cal.n, 7)
        self.assertNotIn("caliber_drift", out["readout.hit"].meta)

    def test_incomparable_contributors_are_recorded_not_silently_merged(self):
        """第三份换了估计器 ⇒ 数值照原样聚合，但口径不一致被点名（不假装它们同一条边）。"""
        agg = Aggregator()
        agg.add(self._bundle("readout.hit", [1.0, 2.0], _caliber(n=2)))
        agg.add(self._bundle("readout.hit", [3.0, 4.0],
                             _caliber(n=2, estimator="other.run", rowset="other_rows")))
        bundle = {b.key: b for b in agg.finalize()}["readout.hit"]
        drift = bundle.meta.get("caliber_drift") or []
        self.assertTrue(any("estimator" in item for item in drift), str(drift))
        self.assertTrue(any("rowset" in item for item in drift), str(drift))
        self.assertEqual(bundle.caliber.n, 4)

    def test_no_finalized_bundle_carries_a_blank_caliber(self):
        """以前这里发的是空 `Caliber()`：一个「怎么算的：没声明」的读数。"""
        agg = Aggregator()
        agg.add(self._bundle("readout.hit", [1.0], _caliber(n=1)))
        for bundle in agg.finalize():
            self.assertNotEqual(bundle.caliber.estimator, "?", bundle.key)
            self.assertNotEqual(bundle.caliber.rowset, "?", bundle.key)
            self.assertEqual(bundle.validate(), [], bundle.key)


if __name__ == "__main__":
    unittest.main()
