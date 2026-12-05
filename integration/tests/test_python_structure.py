"""禁止巨石文件：**硬上限，无基线、无已知例外**。

旧版用 `python_structure_baseline.json` 的 `known_offenders` 把存量巨石登记成合法，
并允许「上调行数需人工复核」——那是把反理念形态冻结成债务账。
现在所有生产源文件一律 ≤ 800 行；要合并大文件就先拆分，没有第二条路。
"""
from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_LINES = 800
ROOTS = ("crates", "atlas_runtime", "python", "scripts")
SUFFIXES = (".py", ".rs")
EXCLUDED_DIRS = {"__pycache__", ".pytest_cache", "target", ".git", "node_modules"}


def source_files() -> dict[str, int]:
    counts: dict[str, int] = {}
    for name in ROOTS:
        base = ROOT / name
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in SUFFIXES:
                continue
            if any(part in EXCLUDED_DIRS for part in path.parts):
                continue
            with path.open(encoding="utf-8", errors="ignore") as handle:
                counts[path.relative_to(ROOT).as_posix()] = sum(1 for _ in handle)
    return counts


class PythonStructureTest(unittest.TestCase):
    def test_scan_is_not_empty(self) -> None:
        self.assertGreater(len(source_files()), 100, "扫描结果异常：几乎没有源文件")

    def test_no_file_exceeds_the_limit(self) -> None:
        offenders = {path: lines for path, lines in source_files().items()
                     if lines > MAX_LINES}
        self.assertFalse(
            offenders,
            "超过 %d 行（禁止巨石文件，没有基线例外，应在合入前拆分）：%s"
            % (MAX_LINES, sorted(offenders.items())),
        )


if __name__ == "__main__":
    unittest.main()
