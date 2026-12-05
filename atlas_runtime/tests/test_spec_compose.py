"""构造侧唯一入口：`adapters.registry.compose`。

spec 的**拼接**只许经过这一个入口：它取适配器**自己声明**的写法，
任何模块都不许再抄一份前缀字面量（判据见
``integration/tests/test_spec_parsing_single_source.py``）。
"""
from __future__ import annotations

import unittest

from atlas_runtime.adapters import registry
from atlas_runtime.adapters.registry import UnknownAdapter


class SpecComposeTest(unittest.TestCase):
    def test_compose_uses_the_scheme_the_adapter_declares(self) -> None:
        rows = registry.self_index()
        self.assertTrue(rows, "注册表自索引为空")
        checked = 0
        for row in rows:
            detail = (row.get("extensions") or {}).get("adapter") or {}
            kinds = [str(k) for k in detail.get("kinds") or ()]
            name = str(detail.get("name") or "")
            if not name or not kinds:
                continue
            checked += 1
            self.assertEqual(registry.compose(name, "/loc"), kinds[0] + "/loc",
                             "compose 没有用适配器自己声明的写法")
        self.assertGreater(checked, 0, "没有可校验的适配器声明")

    def test_compose_and_location_are_inverse(self) -> None:
        spec = registry.compose("specimen", "/loc")
        self.assertEqual(registry.location(spec), "/loc")

    def test_compose_rejects_an_unknown_adapter(self) -> None:
        with self.assertRaises(UnknownAdapter):
            registry.compose("no-such-adapter", "/loc")


if __name__ == "__main__":
    unittest.main()
