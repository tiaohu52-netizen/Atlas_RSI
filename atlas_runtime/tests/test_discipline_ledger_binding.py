"""纪律台账「逐文件额度」自测：等量置换必须红，拆分不打断判据。

台账键是一个文件的冻结额度：模块树里的其它文件不共享额度，所以
「同一模块内 A 文件修一处 + B 文件加一处」这种等量置换会被抓到；
台账键指向的文件改名或搬走时额度随模块树走（目录拆分不丢额度）。

夹具放在 atlas_runtime/tests/_ledger_tmp/（用完即删），不留在树里。
"""
from __future__ import annotations

import json
import shutil
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
ROOT = RUNTIME.parent
for _p in (str(RUNTIME), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime import discipline as engine  # noqa: E402

TMP = HERE / "_ledger_tmp"


class LedgerBindingTest(unittest.TestCase):
    """逐文件额度的判据：存量绿、新增红、等量置换红、拆分不丢额度。"""

    def setUp(self) -> None:
        shutil.rmtree(TMP, ignore_errors=True)
        (TMP / "mod").mkdir(parents=True, exist_ok=True)
        self.module = TMP / "mod.rs"
        self.inner = TMP / "mod" / "inner.rs"
        self.baseline = TMP / "baseline.json"
        self.rule = {
            "id": "ledger_binding_self_test",
            "kind": "no_silent_fallback",
            "patterns": [r"unwrap_or\(\s*0(\.0)?\s*\)"],
            "scope": [TMP.relative_to(ROOT).as_posix()],
            "exclude": [],
        }
        self.module.write_text("fn a() -> f64 { x.unwrap_or(0.0) }\n", encoding="utf-8")
        self.write_baseline({self.module.relative_to(ROOT).as_posix(): 1})
        self.rule["baseline"] = self.baseline.relative_to(ROOT).as_posix()

    def tearDown(self) -> None:
        shutil.rmtree(TMP, ignore_errors=True)

    def write_baseline(self, entries) -> None:
        self.baseline.write_text(json.dumps(entries), encoding="utf-8")

    def violations(self):
        return engine.check_no_silent_fallback(self.rule)

    def test_frozen_stock_is_green(self) -> None:
        self.assertEqual(self.violations(), [])

    def test_equal_substitution_is_red(self) -> None:
        """A 文件修一处 + 同模块 B 文件加一处 = 等量置换，必须红。"""
        self.module.write_text(
            "fn a() -> f64 { x.unwrap_or_else(|| 0.0) }\n", encoding="utf-8")
        self.inner.write_text("fn b() -> f64 { y.unwrap_or(0.0) }\n", encoding="utf-8")
        violations = self.violations()
        self.assertTrue(violations, "等量置换必须红：同模块 A 文件修一处 + B 文件加一处")
        self.assertTrue(any("没有冻结额度" in v["detail"] for v in violations), violations)

    def test_only_delete_is_green(self) -> None:
        self.module.write_text(
            "fn a() -> f64 { x.unwrap_or_else(|| 0.0) }\n", encoding="utf-8")
        self.assertEqual(self.violations(), [])

    def test_only_add_is_red(self) -> None:
        self.module.write_text(
            "fn a() -> f64 { x.unwrap_or(0.0) }\nfn b() -> f64 { y.unwrap_or(0.0) }\n",
            encoding="utf-8")
        violations = self.violations()
        self.assertTrue(violations, "只加不删必须红")
        self.assertTrue(any("超出冻结基线" in v["detail"] for v in violations), violations)

    def test_new_file_gets_no_quota(self) -> None:
        """模块树里的新文件不白拿额度（台账里没有它 ⇒ 没有冻结额度）。"""
        other = TMP / "other.rs"
        other.write_text("fn c() -> f64 { z.unwrap_or(0.0) }\n", encoding="utf-8")
        violations = self.violations()
        self.assertTrue(violations, "新文件不白拿额度")
        self.assertTrue(any("没有冻结额度" in v["detail"] for v in violations), violations)

    def test_split_keeps_the_quota(self) -> None:
        """目录拆分：模块根文件搬进同名子目录 ⇒ 额度随模块树走，判据不失效。"""
        self.module.unlink()
        self.inner.write_text("fn a() -> f64 { x.unwrap_or(0.0) }\n", encoding="utf-8")
        self.assertEqual(self.violations(), [])


if __name__ == "__main__":
    unittest.main()
