"""计算包只能由 `atlas_runtime.ir_doc` 装配。

Python 侧曾有多处各自拼 `atlas.computation/2` 的契约字段；一处漂移，Rust 只会
在求值时拒，而不知道是谁写歪的。这里把「唯一构造器」变成可失败的源码闸：
生产代码里不允许出现手写 `"schema": "atlas.computation/2"` 字面量。

测试目录（`integration/`）不在扫描范围内：验收脚本允许保留独立的参照实现。
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIRS = ("atlas_runtime", "python", "scripts", "tools")
PATTERN = re.compile(r'"schema"\s*:\s*"atlas\.computation/2"')


class IrDocSingleBuilderTest(unittest.TestCase):
    def test_no_handwritten_computation_schema(self) -> None:
        offenders: list[str] = []
        for dirname in SOURCE_DIRS:
            base = ROOT / dirname
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*.py")):
                if "__pycache__" in path.parts:
                    continue
                for number, line in enumerate(
                        path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if PATTERN.search(line):
                        offenders.append(f"{path.relative_to(ROOT)}:{number}")
        self.assertEqual(
            offenders, [],
            "计算包 schema 被手写；请用 atlas_runtime.ir_doc.assemble / Document 装配：\n"
            + "\n".join(offenders))


if __name__ == "__main__":
    unittest.main()
