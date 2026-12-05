"""W24：拆解侧唯一入口 `registry.declared_location` 的等价性与调用点守卫。

十处调用点各自抄了一份适配器声明的前缀字面量。新的唯一入口
`registry.declared_location(adapter, spec)` 按**该适配器自己声明的主写法**
（`kinds[0]`）剥前缀，与 `spec.removeprefix(kinds[0])` **逐位等价**：

* 裸位置原样返回；
* `hf:/x` ⇒ `/x`；
* `hfcfg:/x` **不剥**——`hf` 声明 `("hf:", "hfcfg:")`，但主写法只有 `hf:`，
  `removeprefix("hf:")` 对 `hfcfg:/x` 也不剥前缀，两者一致（这不是行为变更）；
* 空串 ⇒ 空串。

这个文件守两件事：

1. **等价性**：新入口与旧写法在输入矩阵上 0 差异（每个声明了写法的适配器都查，
   已注册与依赖缺失的都算）。
2. **调用点**：那十处必须走注册表入口，不再自带适配器声明的前缀字面量。
"""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from atlas_runtime import adapters
from atlas_runtime.adapters import registry

ROOT = Path(__file__).resolve().parents[2]

#: 十处调用点：它们都必须走 `registry.declared_location`。
CALL_SITES = (
    "atlas_runtime/loop_benchmark.py",
    "atlas_runtime/loop_compact_checkpoint.py",
    "atlas_runtime/loop_execution_checkpoint.py",
    "atlas_runtime/loop_handoff_checkpoint.py",
    "atlas_runtime/loop_weight_edit.py",
    "atlas_runtime/quant_attribution.py",
    "atlas_runtime/modelbest_corpus.py",
    "atlas_runtime/quant_export.py",
    "atlas_runtime/research_context.py",
    "atlas_runtime/weight_row_equivalence.py",
)

#: 代表性输入矩阵：裸位置、主写法、**别的**写法（非主写法）、空串、只有前缀。
INPUTS = ("", "/x", "hf:/x", "hfcfg:/x", "hf:", "hfcfg:", "hf", "x/y", " hf:/x")


def _declared_kinds() -> dict:
    """每个适配器自己声明的 kinds（已注册与依赖缺失的都算上）。"""
    out = {}
    for row in adapters.self_index():
        detail = (row.get("extensions") or {}).get("adapter") or {}
        name = str(detail.get("name") or "")
        if name:
            out[name] = tuple(str(kind) for kind in detail.get("kinds") or ())
    return out


class DeclaredLocationTest(unittest.TestCase):
    def test_it_is_equivalent_to_removeprefix_of_the_primary_kind(self):
        """新入口 ≡ `spec.removeprefix(kinds[0])`：逐个适配器、逐个输入 0 差异。"""
        kinds = _declared_kinds()
        self.assertTrue(kinds, "适配器没有声明任何写法")
        checked = 0
        for name, declared in sorted(kinds.items()):
            if not declared:
                continue
            primary = declared[0]
            for spec in INPUTS:
                with self.subTest(adapter=name, spec=spec):
                    self.assertEqual(
                        registry.declared_location(name, spec),
                        spec.removeprefix(primary),
                    )
                checked += 1
        self.assertGreater(checked, 0, "没有可比对的输入")

    def test_only_the_primary_kind_is_stripped(self):
        """只剥主写法：别的写法原样返回（`hfcfg:/x` 不被剥）。"""
        self.assertEqual(registry.declared_location("hf", "hf:/x"), "/x")
        self.assertEqual(registry.declared_location("hf", "hfcfg:/x"), "hfcfg:/x")
        self.assertEqual(registry.declared_location("hf", "/x"), "/x")
        self.assertEqual(registry.declared_location("hf", ""), "")

    def test_an_unknown_adapter_is_refused(self):
        """名字不存在 ⇒ `UnknownAdapter`（不静默兜底成别的写法）。"""
        with self.assertRaises(registry.UnknownAdapter):
            registry.declared_location("no-such-adapter", "hf:/x")

    def test_an_adapter_without_a_declared_kind_is_refused(self):
        """kinds 为空 ⇒ `ValueError`（不折成空串：空前缀会静默吞掉一切）。"""
        registry.available()          # 先让注册表就位，补丁退出后原样恢复

        class _NoKinds:
            name = "w24-no-kinds"
            kinds = ()

        with mock.patch.dict(registry._REG, {"w24-no-kinds": _NoKinds()}):
            with self.assertRaises(ValueError):
                registry.declared_location("w24-no-kinds", "hf:/x")

    def test_a_broken_dependency_still_yields_the_declared_primary_kind(self):
        """依赖导入失败时，scheme 仍来自适配器**自己声明**的静态源码。

        依赖坏了不是"没人认领"：适配器声明过什么，它就还是什么。这里假装
        hf_generic 的依赖坏掉，入口必须照旧按它自己声明的主写法剥前缀，
        且**不 import** 那个坏掉的依赖。
        """
        original = registry._import_adapter_class

        def broken(module_name, class_name):
            if module_name == "hf_generic":
                raise ImportError("w24: 假装依赖坏了")
            return original(module_name, class_name)

        registry.reset()
        try:
            with mock.patch.object(registry, "_import_adapter_class", broken):
                registry.reset()
                self.assertEqual(registry.declared_location("hf", "hf:/x"), "/x")
                self.assertEqual(registry.declared_location("hf", "hfcfg:/x"), "hfcfg:/x")
                self.assertEqual(registry.declared_location("hf", "/x"), "/x")
        finally:
            registry.reset()
        self.assertEqual(registry.declared_location("hf", "hf:/x"), "/x")

    def test_the_ten_call_sites_go_through_the_registry(self):
        """那十处必须走注册表入口：不再自带适配器声明的前缀字面量。"""
        for rel in CALL_SITES:
            with self.subTest(path=rel):
                text = (ROOT / rel).read_text(encoding="utf-8")
                self.assertIn('registry.declared_location("hf"', text)
                self.assertNotIn('removeprefix("hf:")', text)


if __name__ == "__main__":
    unittest.main()
