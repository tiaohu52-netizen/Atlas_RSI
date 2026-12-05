"""formula_consumed_by 台账的机器义务：公式库登记、迁移台账互斥、例外台账互斥、形状合法。

真实台账走一遍正向义务；临时台账（TemporaryDirectory + mock.patch）逐条塞坏数据，
断言 consumed_by_problems 必须报错——声明类不能靠一份好看的文件把漏绑洗成消费。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

from scripts.gen_formula_execution_manifest import (
    consumed_by_problems,
    formula_rows,
    load_consumed_by,
)

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "integration" / "formula_consumed_by.json"
MIGRATION = ROOT / "integration" / "formula_single_source_manifest.json"
DECLARED = ROOT / "integration" / "formula_declared_not_produced.json"


def _migration() -> List[Dict[str, Any]]:
    return json.loads(MIGRATION.read_text(encoding="utf-8"))


def _registered_ids() -> set:
    return {formula_id for item in _migration() for formula_id in item["formula_ids"]}


def _declared_ids() -> set:
    payload = json.loads(DECLARED.read_text(encoding="utf-8"))
    return {entry["formula_id"] for entry in payload["entries"]}


def _payload() -> Dict[str, Any]:
    return json.loads(LEDGER.read_text(encoding="utf-8"))


class ConsumedByLedgerTest(unittest.TestCase):
    def test_ledger_passes_the_machine_obligations(self) -> None:
        ledger, issues = load_consumed_by()
        self.assertEqual(issues, [])
        self.assertIsNotNone(ledger)
        self.assertEqual(
            consumed_by_problems(ledger, formula_rows(), _migration(), _declared_ids()), [])

    def test_every_formula_id_is_in_the_library(self) -> None:
        rows = formula_rows()
        missing = [entry["formula_id"] for entry in _payload()["entries"]
                   if entry["formula_id"] not in rows]
        self.assertEqual(missing, [])

    def test_no_formula_id_has_a_registered_producer(self) -> None:
        overlap = sorted({entry["formula_id"] for entry in _payload()["entries"]}
                         & _registered_ids())
        self.assertEqual(overlap, [])

    def test_no_formula_id_is_declared_not_produced(self) -> None:
        overlap = sorted({entry["formula_id"] for entry in _payload()["entries"]}
                         & _declared_ids())
        self.assertEqual(overlap, [])

    def test_forty_four_declarations_span_three_subkinds(self) -> None:
        entries = _payload()["entries"]
        self.assertEqual(len(entries), 44)
        counts: Dict[str, int] = {}
        for entry in entries:
            counts[entry["subkind"]] = counts.get(entry["subkind"], 0) + 1
        self.assertEqual(counts, {"direct_evaluate": 15, "ir_document_operator": 11,
                                  "ir_node_construction": 18})

    def test_consumer_site_points_at_a_repository_file(self) -> None:
        for entry in _payload()["entries"]:
            path = ROOT / entry["consumer"]
            self.assertTrue(path.is_file(), entry["formula_id"])
            self.assertTrue(entry["consumer_site"].startswith(entry["consumer"]),
                            entry["formula_id"])


class ConsumedByBreakItTest(unittest.TestCase):
    def _problems(self, entries: List[Dict[str, Any]]) -> List[str]:
        subkinds = _payload()["subkinds"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "formula_consumed_by.json"
            payload = {"subkinds": subkinds, "entries": entries}
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            with mock.patch("scripts.gen_formula_execution_manifest.CONSUMED_BY", path):
                ledger, issues = load_consumed_by()
                self.assertEqual(issues, [])
                self.assertIsNotNone(ledger)
                return consumed_by_problems(ledger, formula_rows(), _migration(),
                                            _declared_ids())

    def _entry(self, formula_id: str) -> Dict[str, Any]:
        entry = dict(_payload()["entries"][0])
        entry["formula_id"] = formula_id
        return entry

    def test_unknown_formula_id_is_rejected(self) -> None:
        problems = self._problems([self._entry("formula_not_in_library")])
        self.assertTrue(any("公式库里没有这条登记行" in note for note in problems), problems)

    def test_registered_producer_is_rejected(self) -> None:
        producer = sorted(_registered_ids())[0]
        problems = self._problems([self._entry(producer)])
        self.assertTrue(any("已在迁移台账的 formula_ids 里" in note for note in problems),
                        problems)

    def test_declared_not_produced_is_rejected(self) -> None:
        declared = sorted(_declared_ids())[0]
        problems = self._problems([self._entry(declared)])
        self.assertTrue(any("已在 declared_not_produced 里" in note for note in problems),
                        problems)

    def test_unknown_subkind_is_rejected(self) -> None:
        entry = self._entry("affine")
        entry["subkind"] = "not_a_subkind"
        problems = self._problems([entry])
        self.assertTrue(any("不在台账词表里" in note for note in problems), problems)

    def test_missing_field_is_rejected(self) -> None:
        entry = self._entry("affine")
        del entry["reason"]
        problems = self._problems([entry])
        self.assertTrue(any("缺字段" in note for note in problems), problems)

    def test_duplicate_registration_is_rejected(self) -> None:
        entry = self._entry("affine")
        problems = self._problems([entry, dict(entry)])
        self.assertTrue(any("重复登记" in note for note in problems), problems)

    def test_missing_ledger_file_is_reported(self) -> None:
        missing = ROOT / "integration" / "w109_missing_ledger.json"
        with mock.patch("scripts.gen_formula_execution_manifest.CONSUMED_BY", missing):
            ledger, issues = load_consumed_by()
        self.assertIsNone(ledger)
        self.assertTrue(any("消费台账不存在" in note for note in issues), issues)


if __name__ == "__main__":
    unittest.main()
