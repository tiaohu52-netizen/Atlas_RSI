"""全规则族杀伤率语料闸（P4 收口）：语料必须与规则表闭合，且每条声明都可核对。

这份闸**现在就能真跑**（纯静态：读规则表源码 + 语料 JSON + 被引用的测试文件），
不依赖二进制。它守的是「实证收口」的前提：变异声明不能凭空发明、不能指向不存在的
规则或测试、也不能有规则被悄悄漏掉。真正的 vacuous=0 实证仍需运行
`check.measure_killrate`（欠在一次性验收门）。
"""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "fixtures" / "killrate"
RULES = ROOT / "crates" / "atlas-check" / "src" / "rules"

MUTATION_FIELDS = ("check", "family", "pointer", "replacement", "mutation")
EVIDENCE_FIELDS = ("rationale", "source_test")
#: `baseline` 逐条可省（省则用族级 `default_baseline`），且可以是「干净基线从哪来」的
#: 文字声明而不是路径；只有写成路径时才核对文件存在。`source_test` 一律严格核对。
BASELINE_PATH = re.compile(r"^[A-Za-z0-9_./\-]+\.(rs|json|py)(::|$)")
#: 引用里的符号只取前导标识符：语料允许在 `file::fn` 后附「（另见 …）」这类说明。
SYMBOL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def referenced_symbol(ref: str) -> str:
    _, _, symbol = ref.partition("::")
    match = SYMBOL.match(symbol.strip())
    return match.group(0) if match else ""


def rule_table_sources() -> list:
    """规则表模块的全部源文件：聚合器 `table.rs` ＋ 它声明的 `table/` 子模块。

    规则行曾在一个 `table.rs` 里，现在按族拆进 `table/*.rs`；聚合器只做拼接，
    规则行都在子模块里，所以「规则表」＝这两处，不能只扫其中一处。
    """
    sources = []
    aggregator = RULES / "table.rs"
    if aggregator.is_file():
        sources.append(aggregator)
    sources.extend(sorted((RULES / "table").rglob("*.rs")))
    return sources


def rule_table_ids() -> set:
    """规则表里登记的规则 id（从 ID_* 常量解析，不手抄名单）。"""
    names = set()
    for path in rule_table_sources():
        names |= set(re.findall(r"id:\s*(ID_[A-Z0-9_]+)\.to_string\(\)",
                                path.read_text(encoding="utf-8")))
    values = {}
    for path in sorted(RULES.rglob("*.rs")):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r'const (ID_[A-Z0-9_]+):\s*&str\s*=\s*"([^"]+)"', text):
            values[match.group(1)] = match.group(2)
    missing = names - set(values)
    assert not missing, f"规则表引用了未解析的 id 常量：{sorted(missing)}"
    return {values[name] for name in names}


def family_files() -> list:
    return sorted(p for p in CORPUS.glob("*.json") if p.name != "UNCOVERED.json")


class KillrateCorpusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = rule_table_ids()
        cls.families = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in family_files()}
        cls.uncovered = json.loads((CORPUS / "UNCOVERED.json").read_text(encoding="utf-8"))

    def test_scan_is_not_empty(self):
        self.assertGreater(len(self.table), 100, "规则表解析不得为空转")
        self.assertGreater(len(self.families), 20, "语料族数不得为空转")

    def test_every_rule_is_either_covered_or_named_uncovered(self):
        covered, named = set(), set()
        for doc in self.families.values():
            covered |= set(doc.get("covered_rules", []))
            named |= {row["rule"] for row in doc.get("uncovered_rules", [])}
        for row in self.uncovered["uncovered"]:
            named |= set(row["rules"])
        unmentioned = self.table - covered - named
        self.assertEqual(unmentioned, set(), f"规则被悄悄漏掉（既无变异也无点名）：{sorted(unmentioned)}")
        unknown = (covered | named) - self.table
        self.assertEqual(unknown, set(), f"语料引用了规则表里没有的 id：{sorted(unknown)}")
        self.assertTrue(covered, "covered_rules 全空＝语料没有杀伤力证据")

    def test_family_names_and_rule_lists_are_consistent(self):
        for stem, doc in self.families.items():
            self.assertEqual(doc["rule_family"], stem, f"{stem}: rule_family 与文件名不一致")
            self.assertTrue(doc["rules"], f"{stem}: rules 为空")
            self.assertLessEqual(set(doc["covered_rules"]), set(doc["rules"]),
                                 f"{stem}: covered_rules 不是 rules 的子集")
            self.assertTrue(doc["killrate_families"], f"{stem}: killrate_families 为空")
            self.assertTrue(doc["mutations"], f"{stem}: 声明了覆盖却没有变异")

    def test_every_mutation_is_complete_and_unique(self):
        for stem, doc in self.families.items():
            seen = set()
            default_baseline = str(doc.get("default_baseline", "")).strip()
            for mutation in doc["mutations"]:
                for field in MUTATION_FIELDS + EVIDENCE_FIELDS:
                    self.assertIn(field, mutation, f"{stem}/{mutation.get('check')}: 缺字段 {field}")
                check = mutation["check"]
                self.assertNotIn(check, seen, f"{stem}: 检查标识重复 {check}")
                seen.add(check)
                self.assertIn(mutation["family"], doc["killrate_families"],
                              f"{stem}/{check}: family 不在本族台账族名单里")
                self.assertTrue(mutation["pointer"].startswith("/"),
                                f"{stem}/{check}: pointer 必须是 JSON pointer")
                self.assertTrue(str(mutation["mutation"]).strip(), f"{stem}/{check}: 变异说明为空")
                self.assertTrue(str(mutation["rationale"]).strip(), f"{stem}/{check}: 缺依据说明")
                baseline = str(mutation.get("baseline", "")).strip() or default_baseline
                self.assertTrue(baseline, f"{stem}/{check}: 既无逐条 baseline 也无族级 default_baseline")

    def test_every_source_test_and_baseline_reference_resolves(self):
        """证据链必须可核对：引用的测试文件与测试函数真的存在。"""
        checked = baselines = 0
        for stem, doc in self.families.items():
            for mutation in doc["mutations"]:
                ref = mutation["source_test"]
                path_part, _, symbol = ref.partition("::")
                path = ROOT / path_part
                self.assertTrue(path.is_file(),
                                f"{stem}/{mutation['check']}: source_test 指向不存在的文件 {path_part}")
                if symbol:
                    text = path.read_text(encoding="utf-8")
                    self.assertRegex(text, r"fn\s+%s\b" % re.escape(referenced_symbol(ref)),
                                     f"{stem}/{mutation['check']}: source_test 指向不存在的测试 {symbol}")
                checked += 1
                baseline = str(mutation.get("baseline", "")).strip()
                if BASELINE_PATH.match(baseline):
                    base_path, _, base_symbol = baseline.partition("::")
                    resolved = ROOT / base_path
                    self.assertTrue(resolved.is_file(),
                                    f"{stem}/{mutation['check']}: baseline 指向不存在的文件 {base_path}")
                    if base_symbol:
                        text = resolved.read_text(encoding="utf-8")
                        self.assertRegex(text, r"fn\s+%s\b" % re.escape(referenced_symbol(baseline)),
                                         f"{stem}/{mutation['check']}: baseline 指向不存在的夹具 {base_symbol}")
                    baselines += 1
        self.assertGreater(checked, 100, "证据链核对不得为空转")
        self.assertGreater(baselines, 20, "路径形态的 baseline 核对不得为空转")

    def test_uncovered_families_are_named_with_reasons(self):
        rows = self.uncovered["uncovered"]
        self.assertTrue(rows, "UNCOVERED 为空＝宣称全族覆盖，必须与闭合检查一致")
        for row in rows:
            self.assertTrue(row["family"], "缺族名")
            self.assertTrue(row["rules"], f"{row['family']}: 未覆盖规则名单为空")
            self.assertTrue(str(row["reason"]).strip(), f"{row['family']}: 缺未覆盖原因")
            self.assertLessEqual(set(row["rules"]), self.table,
                                 f"{row['family']}: 点名了规则表里没有的 id")

    def test_mutations_project_onto_the_request_contract(self):
        """语料能直接投影成 `atlas.rule_killrate_request/1` 的变异集（五个字段齐备）。"""
        for stem, doc in self.families.items():
            for mutation in doc["mutations"]:
                projected = {field: mutation[field] for field in MUTATION_FIELDS}
                self.assertEqual(set(projected), set(MUTATION_FIELDS), f"{stem}: 投影字段不齐")
                self.assertIsInstance(projected["replacement"], (dict, list, str, int, float, bool, type(None)),
                                      f"{stem}/{mutation['check']}: replacement 必须是 JSON 值")


if __name__ == "__main__":
    unittest.main()