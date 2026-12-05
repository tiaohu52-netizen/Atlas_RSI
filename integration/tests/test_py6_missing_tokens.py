"""PY-6 具名缺失升级：中文诊断与英文词同权（W172）。

判据原先只认英文词（missing / unsupported / needs_backend / undetermined），而本仓的
拒绝诊断以中文为主：活例是 `atlas_runtime/gguf_families.py:96`——`facts.get("n_positions") or 0`
之后紧跟 `raise ValueError("…工件没有给")`，中文已经点名缺失，判据却仍记 advisory。
这里用合成源码锁定四件事：中文词生效、英文词不回归、不含缺失词的折叠仍然报、
词表只有一处定义。
"""
from __future__ import annotations

import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import py_standard_gate as gate          # noqa: E402
import py_standard_rules_py6 as rules    # noqa: E402


def py6(source: str) -> list:
    return gate.scan_py_6(ast.parse(source), "probe.py")


class Py6NamedMissingTest(unittest.TestCase):
    def test_chinese_named_missing_upgrade_is_exempt(self) -> None:
        """`工件没有给` 是具名缺失升级：零替身随即被升级成具名错误。"""
        source = (
            "def f(facts):\n"
            "    n = int(facts.get('n_positions') or 0)\n"
            "    if n <= 0:\n"
            "        raise ValueError('工件没有给 n_positions')\n"
            "    return n\n")
        self.assertEqual(py6(source), [], "中文具名缺失升级必须豁免")

    def test_chinese_lack_verb_is_exempt(self) -> None:
        """`缺 <字段>` 是本仓最常见的缺失诊断写法。"""
        source = (
            "def f(spec):\n"
            "    step = spec.get('step') or 0\n"
            "    raise ValueError('adapter 字段缺步数')\n")
        self.assertEqual(py6(source), [], "「缺」点名的缺失升级必须豁免")

    def test_english_token_still_exempt(self) -> None:
        source = (
            "def f(d):\n"
            "    v = d.get('k', 0)\n"
            "    raise ValueError('missing value for k')\n")
        self.assertEqual(py6(source), [])

    def test_fold_without_missing_word_is_still_reported(self) -> None:
        for source in (
                "def f(d):\n    v = d.get('k', 0)\n    raise ValueError('配置必须是对象')\n",
                "def f(d):\n    return d.get('k', 0)\n",
                "def f(x):\n    return x or 0\n"):
            self.assertTrue(py6(source), source)

    def test_default_word_is_not_a_missing_named_upgrade(self) -> None:
        """`缺省` 是本仓对「默认值」的称法：它不是缺失诊断，折叠仍要报。"""
        source = (
            "def f(d):\n"
            "    v = d.get('k', 0)\n"
            "    raise ValueError('按缺省值 0 处理')\n")
        self.assertTrue(py6(source), "缺省不是缺失诊断")

    def test_vocabulary_has_exactly_one_definition(self) -> None:
        pattern = re.compile(r"^\s*PY6_MISSING_TOKENS\s*=", re.M)
        hits = []
        for path in ROOT.rglob("*.py"):
            if ".git" in path.parts or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for _ in pattern.finditer(text):
                hits.append(path.relative_to(ROOT).as_posix())
        self.assertEqual(hits, ["scripts/py_standard_rules_py6.py"])
        self.assertIs(gate.PY6_MISSING_TOKENS, rules.PY6_MISSING_TOKENS)


if __name__ == "__main__":
    unittest.main()
