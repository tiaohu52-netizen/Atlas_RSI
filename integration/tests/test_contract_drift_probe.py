"""W167：只读契约漂移探针的防回归。

两个断言：

1. 干净态：探针在真实树上返回 0，JSON 的 ok=True、drift 为空，并且 checked 里的计数
   证明它确实读了注册表 / 生成物 / 快照（不是「什么都没查就返回 0」）。
2. 红路径：在一份临时副本里把生成物改一个字符，探针必须返回 1 并点名该文件。

探针只读：它只把 atlas schema --all 写进进程临时目录，不写树内 generated/ 与 schemas/。
本测试也不改判据，只调用探针对外承诺的退出码与 JSON 字段。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROBE = os.path.join(ROOT, "scripts", "contract_drift_probe.py")
_DEFAULT_BIN = os.path.join(ROOT, "target", "debug", "atlas.exe" if os.name == "nt" else "atlas")
if not os.path.exists(_DEFAULT_BIN):
    _FALLBACK_BIN = os.path.join(ROOT, ".atlas-bin", "atlas.exe" if os.name == "nt" else "atlas")
    if os.path.exists(_FALLBACK_BIN):
        _DEFAULT_BIN = _FALLBACK_BIN
ATLAS_BIN = os.environ.get("ATLAS_BIN", _DEFAULT_BIN)
GENERATED = os.path.join(ROOT, "atlas_runtime", "contract", "generated")
SCHEMAS = os.path.join(ROOT, "schemas")


def _run_probe(*args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(
        [sys.executable, "-B", PROBE, *args],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", env=env,
    )


class ContractDriftProbeTest(unittest.TestCase):
    def setUp(self):
        if not os.path.exists(ATLAS_BIN):
            self.skipTest("没有 %s；先 cargo build --bin atlas" % ATLAS_BIN)

    def test_probe_reports_the_tree_clean(self):
        """干净态：退出码 0，且判据确实执行了（计数非零、无 drift）。"""
        proc = _run_probe("--atlas-bin", ATLAS_BIN)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["exit"], 0, proc.stdout + proc.stderr)
        self.assertTrue(report["ok"])
        self.assertEqual(report["drift"], [])
        self.assertEqual(report["unverifiable"], [])
        self.assertGreater(report["checked"]["kinds"], 0)
        self.assertGreater(report["checked"]["generated_files_actual"], 0)
        self.assertGreater(report["checked"]["schema_files"], 0)

    def test_probe_detects_a_mutated_generated_file(self):
        """红路径：副本里改一个字符，探针必须返回 1 并点名该文件。"""
        with tempfile.TemporaryDirectory(prefix="atlas-drift-probe-") as tmp:
            shutil.copytree(SCHEMAS, os.path.join(tmp, "schemas"))
            shutil.copytree(GENERATED, os.path.join(tmp, "atlas_runtime", "contract", "generated"))
            shard = os.path.join(tmp, "atlas_runtime", "contract", "generated",
                                 "_families", "weights.py")
            self.assertTrue(os.path.isfile(shard), "分片 weights.py 不存在")
            with open(shard, encoding="utf-8") as handle:
                text = handle.read()
            with open(shard, "w", encoding="utf-8") as handle:
                handle.write(text.replace("weight_structure", "weight_structurX", 1))
            proc = _run_probe("--root", tmp, "--atlas-bin", ATLAS_BIN)
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            report = json.loads(proc.stdout)
            self.assertEqual(report["exit"], 1)
            self.assertFalse(report["ok"])
            paths = [item["path"] for item in report["drift"]]
            self.assertIn("atlas_runtime/contract/generated/_families/weights.py", paths)


if __name__ == "__main__":
    unittest.main()
