"""协议只有一套：这里守跨语言的**结构**，值级检查由纪律引擎统一负责。

原先本文件把 `("atlas.worker", "worker.stdout", "worker.stream")` 抄进闸里，
那是硬编码词表，也只保护了协议常量的一小部分。现在协议常量值从唯一事实源
的 `discipline.single_source_values` 声明推导（见 `test_discipline.py`），
新增字段自动纳入检查；本文件只断言 Rust / Python / CLI 确实指向同一份文件。
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CRATES = ROOT / "crates"
CONTRACT_FILE = ROOT / "atlas_runtime" / "data" / "worker_protocol.json"


class ProtocolStructureTest(unittest.TestCase):
    def _modules_defining(self, symbol: str) -> list:
        """在 python/ 下找到定义该符号的模块文本（worker 拆分后模块会搬家，不写死文件名）。"""
        found = []
        base = ROOT / "python"
        for path in sorted(base.rglob("*.py")):
            if "tests" in path.relative_to(base).parts:
                continue
            text = path.read_text(encoding="utf-8")
            if "def %s(" % symbol in text:
                found.append(text)
        return found

    def test_contract_declares_its_own_discipline_scope(self) -> None:
        doc = json.loads(CONTRACT_FILE.read_text(encoding="utf-8"))
        paths = doc.get("discipline", {}).get("single_source_values", [])
        self.assertTrue(paths, "事实源必须声明哪些路径的值只允许由它写一次")
        for dotted in paths:
            cur = doc
            for key in dotted.split("."):
                cur = cur[key]
            self.assertTrue(cur, "%r 在事实源里是空的" % dotted)

    def test_rust_core_consumes_the_same_data_file(self) -> None:
        core = (CRATES / "atlas-core" / "src" / "protocol.rs").read_text(encoding="utf-8")
        self.assertIn('include_str!("../../../atlas_runtime/data/worker_protocol.json")', core)
        self.assertNotIn("pub const WORKER_PROTOCOL_VERSION", core,
                         "Rust 不得再维护第二份版本常量")
        for fn in ("worker_protocol_contract", "worker_protocol_version",
                   "worker_protocol_interface"):
            self.assertIn("pub fn %s(" % fn, core)

    def test_python_consumes_the_same_data_file(self) -> None:
        worker = (ROOT / "python" / "worker_protocol.py").read_text(encoding="utf-8")
        self.assertIn('"atlas_runtime", "data", "worker_protocol.json"', worker)
        self.assertIn("def worker_protocol_contract(", worker)
        self.assertNotIn("from atlas_runtime import", worker,
                         "线格式层不得依赖运行时包（ATLAS_RUNTIME_ROOT 可指向替身运行时）")
        entry = (ROOT / "python" / "atlas_worker.py").read_text(encoding="utf-8")
        # worker 拆分后：入口把每个请求交给版本守卫，版本值由守卫从唯一事实源取。
        self.assertIn("worker_protocol_version", entry)
        self.assertIn("require_supported_version(", entry)
        guards = self._modules_defining("require_supported_version")
        self.assertTrue(guards, "python/ 下找不到 require_supported_version 的定义")
        self.assertTrue(any("worker_protocol_version()" in text for text in guards),
                        "版本守卫必须真的调用 worker_protocol_version()（值来自唯一事实源）")
        channels = (ROOT / "atlas_runtime" / "channels" / "protocol.py").read_text(encoding="utf-8")
        self.assertIn('data_tables.ref("worker_protocol", "value_states"', channels)

    def test_cli_exports_and_consumes_without_redefining(self) -> None:
        main = (CRATES / "atlas-cli" / "src" / "main.rs").read_text(encoding="utf-8")
        for command in ("protocol", "discipline", "consume"):
            self.assertIn('"%s" => commands::cmd_%s(rest)' % (command, command), main)
        commands = (CRATES / "atlas-cli" / "src" / "commands.rs").read_text(encoding="utf-8")
        self.assertIn("atlas_core::worker_protocol_contract()", commands)
        self.assertIn("fn consume_value(", commands)
        # 协议常量值不得出现在 CLI 源码里（值从数据文件声明推导，闸不抄词表）
        doc = json.loads(CONTRACT_FILE.read_text(encoding="utf-8"))
        for dotted in doc["discipline"]["single_source_values"]:
            cur = doc
            for key in dotted.split("."):
                cur = cur[key]
            values = [cur] if isinstance(cur, str) else list(cur.values())
            for value in values:
                if len(value) >= 4:
                    self.assertNotIn(value, commands, "CLI 重写了协议常量 %r" % value)


if __name__ == "__main__":
    unittest.main()
