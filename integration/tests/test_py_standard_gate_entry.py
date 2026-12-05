#!/usr/bin/env python3
"""py_standard_gate 的入口一致性：文档写的运行方式必须真出结论，且与库入口相同。

W171 实测事实：本模块没有 `if __name__ == "__main__"`，按旧 docstring 的
`python3 scripts/py_standard_gate.py` 运行是 RC=0、零输出的空操作；
`main([])` 库入口与注册入口 `atlas tool py_standard_gate` 都会打印
`py_standard_gate: N files, ... advisories ...`。

PY-8（单进程入口）判据原文是「In every module except the baseline `worker_entry`」，
扫描根含 `scripts`，所以本模块的进程入口是 `atlas_runtime/data/py_discipline.json`
`tools` 表登记的 `atlas tool py_standard_gate` 路由，库侧是 `main(argv) -> int`。
本文件锁住三件事：

1. docstring 里出现的每条 `py_standard_gate` 命令行都真的打印结论（空操作会让本测试红）；
2. 库入口 `main([])` 的退出码与 advisories 计数，并与 `--report` 产物逐项对账；
3. 两条入口的摘要逐项一致，且模块只有这一个进程入口（PY-8 自检）。
"""
from __future__ import annotations

import ast
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import py_standard_gate as gate  # noqa: E402

ATLAS_BIN = Path(os.environ.get("ATLAS_BIN") or
                 ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas"))
GATE = ROOT / "scripts" / "py_standard_gate.py"
TOOLS_TABLE = ROOT / "atlas_runtime" / "data" / "py_discipline.json"

#: docstring 里会出现的启动器；只有这些开头的行才当作「文档给出的运行方式」。
LAUNCHERS = {"atlas", "./target/debug/atlas", "target/debug/atlas",
             "python", "python3", "python3.10", "python3.11", "python3.12"}
BRACKETED = re.compile(r"\s*\[[^\]]*\]")
SUMMARY = re.compile(
    r"py_standard_gate: (\d+) files, (\d+) configured violations, (\d+) advisories, "
    r"unbaselined=(\d+), grown=(\d+), stale=(\d+), shrunk=(\d+)")


def gate_docstring():
    return ast.get_docstring(ast.parse(GATE.read_text(encoding="utf-8"))) or ""


def documented_commands(doc):
    """docstring 里每条提到 py_standard_gate 的命令行（去掉方括号可选参数）。"""
    out = []
    for raw in doc.splitlines():
        line = BRACKETED.sub("", raw).strip()
        if "py_standard_gate" not in line:
            continue
        try:
            tokens = shlex.split(line)
        except ValueError:
            continue
        if tokens and tokens[0] in LAUNCHERS:
            out.append(tokens)
    return out


_RESULTS = {}


def run_invocation(tokens):
    # 同一入口在同一进程内只真跑一次：闸只读，结论可复用。
    key = ("invoke", tuple(tokens))
    if key not in _RESULTS:
        if tokens[0] in ("atlas", "./target/debug/atlas", "target/debug/atlas"):
            argv = [str(ATLAS_BIN)] + tokens[1:]
        else:
            argv = [sys.executable] + tokens[1:]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        _RESULTS[key] = subprocess.run(argv, cwd=str(ROOT), capture_output=True,
                                     text=True, encoding="utf-8", env=env)
    return _RESULTS[key]


LIBRARY_CODE = ("import sys; sys.path.insert(0, 'scripts'); "
                "import py_standard_gate as g; raise SystemExit(g.main(sys.argv[1:]))")


def run_library(args):
    # 库入口：同一组参数在同一进程内只真跑一次。
    key = ("library", tuple(args))
    if key not in _RESULTS:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        _RESULTS[key] = subprocess.run(
            [sys.executable, "-B", "-c", LIBRARY_CODE] + list(args),
            cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", env=env)
    return _RESULTS[key]


def summary_of(proc):
    match = SUMMARY.search(proc.stdout)
    return tuple(int(g) for g in match.groups()) if match else None


class DocumentedEntryTest(unittest.TestCase):
    def test_docstring_documents_a_real_entry(self):
        commands = documented_commands(gate_docstring())
        self.assertTrue(commands, "docstring 必须给出至少一条 py_standard_gate 运行方式")
        for tokens in commands:
            if tokens[:2] == ["atlas", "tool"]:
                with TOOLS_TABLE.open(encoding="utf-8") as handle:
                    tools = json.load(handle)["tables"]["tools"]["value"]
                self.assertIn(tokens[2], tools,
                              "docstring 指向未登记的工具路由：%s" % (tokens[2],))
                self.assertEqual(tools[tokens[2]]["path"], "scripts/py_standard_gate.py")

    def test_every_documented_invocation_prints_a_verdict(self):
        """文档给出的每条运行方式都要打印结论：空操作（RC=0、零输出）在这里红。"""
        commands = documented_commands(gate_docstring())
        self.assertTrue(commands)
        for tokens in commands:
            proc = run_invocation(tokens)
            self.assertIn(proc.returncode, (0, 1),
                          "%s 退出码 %d（2=用法/IO 错误）" % (" ".join(tokens), proc.returncode))
            self.assertIsNotNone(summary_of(proc),
                                 "%s 没有打印结论：stdout=%r stderr=%r"
                                 % (" ".join(tokens), proc.stdout, proc.stderr))


class LibraryEntryTest(unittest.TestCase):
    def test_library_entry_exit_code_and_advisory_count(self):
        proc = run_library([])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        summary = summary_of(proc)
        self.assertIsNotNone(summary, "库入口没有打印摘要：%r" % (proc.stdout,))
        files, configured, advisories = summary[0], summary[1], summary[2]
        self.assertGreater(advisories, 0, "advisories 计数不应为 0（否则扫描范围或规则集缩水）")
        self.assertGreater(files, 0)
        report_path = Path(tempfile.mkdtemp(prefix="py-gate-entry-")) / "gate.json"
        proc_report = run_library(["--report", str(report_path)])
        self.assertEqual(proc_report.returncode, 0, proc_report.stdout + proc_report.stderr)
        with report_path.open(encoding="utf-8") as handle:
            report = json.load(handle)
        self.assertEqual(len(report["advisories"]), advisories)
        self.assertEqual(len(report["violations"]), configured)


class EntryConsistencyTest(unittest.TestCase):
    def test_both_entries_agree(self):
        commands = documented_commands(gate_docstring())
        library = run_library([])
        self.assertEqual(library.returncode, 0, library.stdout + library.stderr)
        self.assertIsNotNone(summary_of(library))
        for tokens in commands:
            proc = run_invocation(tokens)
            self.assertEqual(proc.returncode, library.returncode,
                             "%s 与库入口退出码不同" % (" ".join(tokens),))
            self.assertEqual(summary_of(proc), summary_of(library),
                             "%s 与库入口摘要不同" % (" ".join(tokens),))

    def test_module_has_a_single_process_entry(self):
        """PY-8 自检：进程入口就是注册路由加库函数，判据用闸自己的 scan_py_8。"""
        tree = ast.parse(GATE.read_text(encoding="utf-8"))
        hits = gate.scan_py_8(tree, "scripts/py_standard_gate.py",
                              "python/atlas_worker.py")
        self.assertEqual([], hits, [(h.line, h.evidence) for h in hits])


if __name__ == "__main__":
    unittest.main()
