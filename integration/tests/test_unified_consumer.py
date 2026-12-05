"""CLI 是统一消费方：`atlas consume` 必须能消费协议声明的每一种结果形状。

变体名从唯一事实源 `worker_protocol.json` 推导，测试不抄词表；
协议里新增一种响应变体 ⇒ 本测试自动要求消费方也支持它（纪律扩展）。
"""
from __future__ import annotations
import os

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ATLAS_BIN = ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")
CONTRACT_FILE = ROOT / "atlas_runtime" / "data" / "worker_protocol.json"


class UnifiedConsumerTest(unittest.TestCase):
    def test_consume_covers_every_declared_response_variant(self) -> None:
        self.assertTrue(ATLAS_BIN.is_file(), "先构建 atlas 二进制")
        doc = json.loads(CONTRACT_FILE.read_text(encoding="utf-8"))
        variants = list(doc["variants"].values())
        self.assertTrue(variants)
        lines = [json.dumps({name: {"n_rows": 0}}) for name in variants]
        lines.append(json.dumps({"kind": "component_result", "value": 1}))
        result = subprocess.run(
            [str(ATLAS_BIN), "consume", "--json"],
            input="\n".join(lines) + "\n", text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        consumed = json.loads(result.stdout)
        self.assertEqual(len(consumed), len(variants) + 1)
        self.assertEqual([item["consumer"] for item in consumed],
                         ["atlas.consume"] * len(consumed))
        self.assertEqual([item["source"] for item in consumed],
                         ["worker"] * len(variants) + ["component"])
        self.assertEqual({item["protocol_version"] for item in consumed},
                         {str(doc["version"])})

    def test_discipline_result_is_consumed_by_cli(self) -> None:
        """Python 引擎生产检查结果，CLI 统一消费并标注来源。"""
        self.assertTrue(ATLAS_BIN.is_file(), "先构建 atlas 二进制")
        result = subprocess.run(
            [str(ATLAS_BIN), "discipline", "--json"],
            text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        doc = json.loads(result.stdout)
        self.assertEqual(doc["consumer"], "atlas.consume")
        self.assertEqual(doc["source"], "discipline-engine")
        self.assertTrue(doc["result"]["ok"], doc["result"]["violations"])
        declared = json.loads((ROOT / "discipline" / "rules.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["result"]["rules"],
                         [rule["id"] for rule in declared["rules"]])


if __name__ == "__main__":
    unittest.main()
