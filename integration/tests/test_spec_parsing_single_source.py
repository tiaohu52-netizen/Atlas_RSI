"""模型 spec 的拆解只允许发生在 `atlas_runtime.adapters.spec`。

scheme 名单**从适配器自己的声明动态取**（不是测试抄一份）；判据唯一、
容器准入读事实表等结构约束由 `discipline/rules.json` + 引擎统一反向检查，
本文件只保留需要运行时自索引的动态部分与委托断言。
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

from atlas_runtime import adapters

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIRS = ("atlas_runtime", "python", "scripts", "tools")
ADAPTERS = ROOT / "atlas_runtime" / "adapters"


def _declared_schemes() -> set[str]:
    schemes: set[str] = set()
    for row in adapters.self_index():
        adapter = (row.get("extensions") or {}).get("adapter") or {}
        schemes.update(str(kind) for kind in adapter.get("kinds") or ())
    return schemes


class SpecParsingSingleSourceTest(unittest.TestCase):
    def test_scripts_do_not_parse_declared_schemes_themselves(self) -> None:
        schemes = sorted(s for s in _declared_schemes() if s)
        self.assertTrue(schemes, "适配器没有声明任何 scheme")
        patterns = [re.compile(r"startswith\(\s*['\"]%s['\"]" % re.escape(s))
                    for s in schemes]
        patterns += [re.compile(r"['\"]%s['\"]\s*\+" % re.escape(s)) for s in schemes]
        # 拆解形态：用**声明过的写法字面量**去切 spec。只认字面量——与 spec 无关的
        # 字符串切分（路径、日志、摘要前缀）不是 spec 拆解，不该被这个判据看见。
        patterns += [re.compile(r"(?:removeprefix|lstrip|partition|split)\(\s*['\"]%s['\"]"
                                % re.escape(s)) for s in schemes]
        offenders: list[str] = []
        for dirname in SOURCE_DIRS:
            base = ROOT / dirname
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*.py")):
                if "__pycache__" in path.parts or "tests" in path.parts:
                    continue
                if path.name.startswith("test_"):
                    continue
                for number, line in enumerate(
                        path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if any(pattern.search(line) for pattern in patterns):
                        offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
        self.assertEqual(offenders, [],
                         "模型 spec 在适配器之外被拆解；请用 `adapters.location(spec)`：\n"
                         + "\n".join(offenders))

    def test_both_claim_methods_delegate_to_the_single_rule(self) -> None:
        for name in ("base.py", "registry.py"):
            with self.subTest(module=name):
                text = (ADAPTERS / name).read_text(encoding="utf-8")
                self.assertIn("from .spec import claim", text)
                self.assertIn("return claim(", text)
                self.assertNotIn('partition(":")', text)

    def test_container_kind_reads_format_facts_from_data(self) -> None:
        weights = (ROOT / "atlas_runtime" / "weights.py").read_text(encoding="utf-8")
        self.assertIn('_container("magic")', weights,
                      "容器判定必须读格式事实表里的 magic")
        paths = (ROOT / "atlas_runtime" / "paths.py").read_text(encoding="utf-8")
        self.assertIn("_container_magic()", paths)
        self.assertNotIn("glob(", paths,
                         "默认工件发现不得按文件名/后缀，只能按容器内容")


if __name__ == "__main__":
    unittest.main()
