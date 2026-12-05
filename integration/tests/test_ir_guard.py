"""IR 保障器：**保证实现，不钉死输出**。

上一版照搬 archify 的 byte-level golden pin，把生成器当前字段措辞冻成不可改，
本身就是「测试制约实现」。这里改成性质断言：任意 L1 读数 × 任意已登记折叠量
都能生成合法 IR、重生成逐字节一致、公式来自 Rust 公式库、求值必带 derivation。
生成器的实现可以自由演进，只要这些性质仍成立。
"""
from __future__ import annotations
import os

import json
import subprocess
import unittest
from pathlib import Path

from atlas_runtime import data_tables, ir_eval
from atlas_runtime import ir_guard as guard

ROOT = Path(__file__).resolve().parents[2]
ATLAS_BIN = ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")

CASES = [
    {"x": [1.0, 2.0, 3.0, 4.0]},
    {"x": [0.5, -1.5, 7.0]},
    {"x": [3.0]},
]


def available_folds() -> list[str]:
    """折叠量名从数据声明取，测试不抄名单。"""
    specs = data_tables.entries("summary_formulas", "folds")
    gaps = data_tables.entries("summary_formulas", "needs_formula")
    return sorted(
        name for name, spec in specs.items()
        if isinstance(spec, dict) and spec.get("formula")
        and not spec.get("params") and str(spec.get("param", "x")) == "x"
        and name not in gaps
    )


class IrGuardPropertiesTest(unittest.TestCase):
    def test_any_l1_readings_produce_rebuildable_ir(self) -> None:
        folds = available_folds()
        self.assertTrue(folds)
        for readings in CASES:
            with self.subTest(readings=readings):
                doc = guard.build(readings, folds, doc_id="ir.guard.property")
                self.assertEqual(doc["schema"], guard.COMPUTATION_SCHEMA)
                self.assertEqual(len(doc["nodes"]), len(folds))
                self.assertEqual(len(doc["outputs"]), len(folds))
                report = guard.check_document(doc)
                self.assertEqual(report["status"], "generated", report["problems"])

    def test_node_ops_come_from_the_rust_formula_library(self) -> None:
        signatures = ir_eval.formula_signatures()
        doc = guard.build(CASES[0], available_folds())
        for node in doc["nodes"]:
            op = str(node["op"]).removeprefix("atlas.")
            self.assertIn(op, signatures, "节点 %r 用了公式库里没有的 op" % node["id"])

    def test_derive_carries_derivation_and_matches_independent_oracle(self) -> None:
        readings = CASES[0]
        derived = guard.derive(readings, ["mean", "sum"])
        self.assertEqual(derived["mean"]["value"], sum(readings["x"]) / len(readings["x"]))
        self.assertEqual(derived["sum"]["value"], sum(readings["x"]))
        for name, item in derived.items():
            derivation = item["derivation"]
            self.assertTrue(derivation["method"], "%s 缺 method" % name)
            self.assertTrue(derivation["provenance"]["evaluator"], "%s 缺 evaluator" % name)
            self.assertEqual(derivation["value"], item["value"])
            self.assertTrue(item["computation_ref"].startswith("sha256:"))

    def test_missing_l1_input_fails_instead_of_defaulting(self) -> None:
        with self.assertRaises(guard.IrGuardError):
            guard.derive({"y": [1.0]}, ["mean"])

    def test_unregistered_fold_fails_instead_of_guessing(self) -> None:
        with self.assertRaises(guard.IrGuardError):
            guard.build(CASES[0], ["not_a_registered_fold"])

    def test_handwritten_document_without_role_is_not_a_contract(self) -> None:
        doc = guard.build(CASES[0], ["mean"])
        doc["meta"].pop("generated_by")
        report = guard.check_document(doc)
        self.assertEqual(report["status"], "invalid")
        self.assertTrue(any("手写" in item for item in report["problems"]))

    def test_repo_ir_documents_are_recursively_classified_by_the_guard(self) -> None:
        report = guard.guard_directory(str(ROOT.joinpath("ir")))
        self.assertEqual(report["counts"]["invalid"], 0,
                         [row for row in report["documents"] if row["status"] == "invalid"])
        self.assertGreater(report["counts"]["spec"], 0)
        for row in report["documents"]:
            self.assertIn(row["status"], ("generated", "spec"))


class IrGuardCliTest(unittest.TestCase):
    def test_atlas_ir_derive_is_a_first_class_cli_entry(self) -> None:
        self.assertTrue(ATLAS_BIN.is_file(), "先构建 atlas 二进制")
        request = json.dumps({"readings": CASES[0], "folds": ["mean", "sum"]})
        result = subprocess.run(
            [str(ATLAS_BIN), "ir", "derive", "--json"],
            input=request + "\n", text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        doc = json.loads(result.stdout)
        self.assertEqual(doc["consumer"], "atlas.consume")
        self.assertEqual(doc["source"], "ir-guard")
        self.assertEqual(doc["result"]["mean"]["value"], 2.5)

    def test_atlas_ir_guard_reports_classification(self) -> None:
        self.assertTrue(ATLAS_BIN.is_file(), "先构建 atlas 二进制")
        result = subprocess.run(
            [str(ATLAS_BIN), "ir", "guard", "--json"],
            text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        doc = json.loads(result.stdout)["result"]
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["counts"]["invalid"], 0)


if __name__ == "__main__":
    unittest.main()
