"""`normalize` 组件的代码判据（设计 §4 / §2.3）：IR 定义 → 规范形与内容摘要。

对应设计的两条：

* §2.3「估计器与聚合的身份 = 其 IR 定义经规范化后的内容摘要；名字只作展示」——
  这里锁的就是**换名字不换摘要、换数学一定换摘要**；
* §4 组件表：`normalize` 是组件（以 IR 片段为输入、以值为输出，可替换、可删除），
  IR 本身不是组件。

跑的是真实 `atlas` 二进制的 `atlas component invoke`（不新增入口，PY-8）；
schema id 一律从生成的契约表读，源码里不写 `"atlas.xxx/n"` 字面量（PY-7）。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ATLAS_BIN = os.environ.get("ATLAS_BIN") or os.path.join(ROOT, "target", "debug", "atlas")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from atlas_runtime.contract import SCHEMA_IDS  # noqa: E402  (PY-7：契约只从生成表取)

REQUEST_SCHEMA = SCHEMA_IDS["normalize_request"]
DIGESTS_SCHEMA = SCHEMA_IDS["normalized_definition"]

MEAN_OVER_ROWS = 'formula mean_over_rows(rows: count[]) -> count @op="pool.row_mean" = mean(rows)'
ROW_AVERAGE = 'formula row_average(values: count[]) -> count @op="pool.average" = mean(values)'
MEDIAN_OVER_ROWS = 'formula row_median(rows: count[]) -> count = median(rows)'


def _wrap(schema: str, body: dict) -> dict:
    return {"kind": "inline", "value": {"schema": schema, "value": body}}


class NormalizeComponentE2ETest(unittest.TestCase):
    """真实二进制里的 `normalize.definition`。"""

    def setUp(self):
        if not os.path.exists(ATLAS_BIN):
            self.skipTest("需要 %s；先 `cargo build --bin atlas`" % ATLAS_BIN)
        self.tmp = tempfile.mkdtemp(prefix="atlas-normalize-e2e-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _invoke(self, sources, select, shipped=True, extra_display=None):
        request = _wrap(REQUEST_SCHEMA, {
            "schema": REQUEST_SCHEMA,
            "sources": sources,
            "select": select,
            "shipped": shipped,
            "extra_display_attrs": extra_display or [],
        })
        req_path = os.path.join(self.tmp, "request.json")
        out_path = os.path.join(self.tmp, "result.json")
        with open(req_path, "w", encoding="utf-8") as handle:
            json.dump({"operation": "normalize.definition",
                       "inputs": {"request": request}}, handle, ensure_ascii=False)
        proc = subprocess.run([ATLAS_BIN, "component", "invoke", req_path, "--out", out_path],
                              cwd=ROOT, capture_output=True, text=True)
        self.assertTrue(os.path.exists(out_path), proc.stdout + proc.stderr)
        with open(out_path, encoding="utf-8") as handle:
            return json.load(handle)

    def _digests(self, sources, select, **kwargs):
        result = self._invoke(sources, select, **kwargs)
        self.assertEqual(result.get("status"), "ready",
                         json.dumps(result.get("issues"), ensure_ascii=False)[:400])
        value = (result.get("output") or {}).get("value") or {}
        return {item["name"]: item for item in value.get("definitions") or []}, value

    def test_renaming_a_definition_does_not_change_its_identity(self):
        """§2.3 第一侧病：同义不同名被拒。换展示名 / 形参名都不该产生新估计器。"""
        items, _ = self._digests([MEAN_OVER_ROWS, ROW_AVERAGE], ["mean_over_rows", "row_average"])
        self.assertEqual(items["mean_over_rows"]["digest"], items["row_average"]["digest"])
        # 摘要仍然是带算法前缀的摘要，不是短哈希冒充。
        self.assertTrue(items["mean_over_rows"]["digest"].startswith("sha256:"))
        self.assertEqual(len(items["mean_over_rows"]["digest"]), len("sha256:") + 64)

    def test_changing_the_math_changes_the_identity(self):
        """另一侧病：同名不同义被当成可比。换个归核算子就必须是两个身份。"""
        items, _ = self._digests([MEAN_OVER_ROWS, MEDIAN_OVER_ROWS],
                                 ["mean_over_rows", "row_median"])
        self.assertNotEqual(items["mean_over_rows"]["digest"], items["row_median"]["digest"])

    def test_canonical_text_is_reviewable_and_drops_bound_names(self):
        """规范形给人逐行复核：绑定名（形参名）不出现，位置与类型出现。"""
        items, _ = self._digests([MEAN_OVER_ROWS], ["mean_over_rows"], shipped=False)
        canonical = items["mean_over_rows"]["canonical"]
        self.assertIn("kind=formula", canonical)
        self.assertIn("arity=1", canonical)
        self.assertIn("param[0]=unit(count)#1[_]", canonical)   # 秩 1、一条匿名轴
        self.assertIn("body=(prim(mean) p0)", canonical)
        self.assertIn("return=unit(count)#0[]", canonical)
        self.assertNotIn("rows", canonical, "形参名是绑定名，不进摘要")
        self.assertNotIn("mean_over_rows", canonical, "展示名不进摘要")
        self.assertNotIn("pool.row_mean", canonical, "@op 是路由，不进摘要")

    def test_display_attributes_are_not_identity_but_math_attributes_are(self):
        """`@op` / `@family` / `@level` 只作展示；其它属性参与摘要。"""
        strict = 'formula a(x: count[]) -> count @comparability="strict" = mean(x)'
        lenient = 'formula b(x: count[]) -> count @comparability="lenient" = mean(x)'
        items, _ = self._digests([strict, lenient], ["a", "b"], shipped=False)
        self.assertNotEqual(items["a"]["digest"], items["b"]["digest"])
        # 调用方只能**扩充**展示属性；扩了之后同一份数学回到同一个身份。
        merged, _ = self._digests([strict, lenient], ["a", "b"], shipped=False,
                                  extra_display=["comparability"])
        self.assertEqual(merged["a"]["digest"], merged["b"]["digest"])

    def test_shipped_definitions_are_reachable_and_deterministic(self):
        """分发的公式库是同一套规范化规则的输入；两次调用摘要逐字符相同。"""
        first, document = self._digests([], ["entropy"])
        second, _ = self._digests([], ["entropy"])
        self.assertEqual(first["entropy"]["digest"], second["entropy"]["digest"])
        self.assertEqual(document.get("format"), "atlas.normalize/1")
        self.assertTrue(document.get("shadowed") in (None, []))

    def test_overriding_a_shipped_definition_is_visible(self):
        """同名覆盖必须写在产物里，不静默替换分发定义。"""
        own = "formula entropy(p: scalar[vocab]) -> scalar = sum(p)"
        items, document = self._digests([own], ["entropy"])
        self.assertEqual(document.get("shadowed"), ["entropy"])
        self.assertIn("body=(prim(sum) p0)", items["entropy"]["canonical"])

    def test_unreachable_reference_is_reported_not_defaulted(self):
        """引用不到的名字是错误 + 点名，不折叠成 0、不猜一个实现。"""
        broken = "formula broken(x: count[]) -> count = helper(x)"
        result = self._invoke([broken], ["broken"], shipped=False)
        self.assertEqual(result.get("status"), "error")
        issues = result.get("issues") or []
        self.assertTrue(issues, "缺定义必须说明原因")
        text = json.dumps(issues, ensure_ascii=False)
        self.assertIn("helper", text)
        self.assertIn("normalize_input_invalid", text)


if __name__ == "__main__":
    unittest.main()
