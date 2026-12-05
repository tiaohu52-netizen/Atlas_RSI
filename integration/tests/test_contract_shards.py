"""契约分片的回归闸：分片聚合出来的表必须与 Rust 注册表逐键逐值逐顺序一致。

背景：生成物从「一个巨石模块」改成「按 family 分片 + 薄聚合器」之后，多出两个新风险，
这里各钉一条：

1. **顺序漂移**：按 family 拼接出来的字典，键顺序不再等于 `atlas schema --list` /
   `atlas schema --versions` 的输出顺序。分片条目带原始序号就是为了钉住这一点——
   字节比对（`test_contract_generated.py`）只能证明「文件等于生成器的输出」，
   证明不了「生成器的输出等于注册表的顺序」。
2. **入口空转**：生成器脚本以前没有 `__main__` 守卫，脚本自述的直跑用法
   `python3 scripts/gen_python_contract.py --check` 跑完什么也不做（退出码 0、无输出），
   文档与注释都在教人用一条不生效的命令。这里要求直跑入口与 `atlas tool` 入口都真的
   比对，并且给出同一个结论。

生成物的**字节**一致性由 `integration/tests/test_contract_generated.py` 负责；
这里补的是语义面：顺序、类型、入口有效性。
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_DEFAULT_BIN = os.path.join(ROOT, "target", "debug", "atlas.exe" if os.name == "nt" else "atlas")
if not os.path.exists(_DEFAULT_BIN):
    _FALLBACK_BIN = os.path.join(ROOT, ".atlas-bin", "atlas.exe" if os.name == "nt" else "atlas")
    if os.path.exists(_FALLBACK_BIN):
        _DEFAULT_BIN = _FALLBACK_BIN
ATLAS_BIN = os.environ.get("ATLAS_BIN", _DEFAULT_BIN)
GENERATED_DIR = os.path.join(ROOT, "atlas_runtime", "contract", "generated")
SCRIPT = os.path.join(ROOT, "scripts", "gen_python_contract.py")
ID_RE = re.compile(r"^atlas(\.[a-z_0-9]+)+/\d+$")
MAX_LINES = 800


def _registry(args: list) -> list:
    proc = subprocess.run([ATLAS_BIN] + args, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8")
    if proc.returncode != 0:
        raise AssertionError(proc.stdout + proc.stderr)
    return proc.stdout.splitlines()


def _check(script: bool) -> subprocess.CompletedProcess:
    """跑生成器的 --check：script=True 走脚本直跑入口，否则走 `atlas tool` 入口。"""
    argv = ([sys.executable, "-B", SCRIPT, "--check"] if script
             else [ATLAS_BIN, "tool", "gen_python_contract", "--check"])
    env = dict(os.environ, ATLAS_BIN=ATLAS_BIN, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", env=env)


class ContractShardTest(unittest.TestCase):
    def test_schema_ids_follow_registry_order(self):
        """SCHEMA_IDS 的键顺序 == `atlas schema --list` 的输出顺序。"""
        if not os.path.exists(ATLAS_BIN):
            self.skipTest("没有 %s；先 `cargo build --bin atlas`" % ATLAS_BIN)
        from atlas_runtime.contract.generated import SCHEMA_IDS
        kinds = []
        for line in _registry(["schema", "--list"]):
            cells = [c.strip() for c in line.split("\t")]
            if len(cells) >= 2 and ID_RE.match(cells[1]):
                kinds.append(cells[0])
        self.assertTrue(kinds)
        self.assertEqual(list(SCHEMA_IDS), kinds)

    def test_artifact_tables_follow_registry_order(self):
        """ARTIFACT_IDS / ARTIFACT_ID_STATES 的键顺序 == `atlas schema --versions` 的顺序。"""
        if not os.path.exists(ATLAS_BIN):
            self.skipTest("没有 %s；先 `cargo build --bin atlas`" % ATLAS_BIN)
        from atlas_runtime.contract.generated import ARTIFACT_IDS, ARTIFACT_ID_STATES
        versions = []
        for line in _registry(["schema", "--versions"]):
            cells = [c.strip() for c in line.split("\t")]
            if len(cells) >= 4 and ID_RE.match(cells[2]):
                versions.append((cells[0], int(cells[1])))
        self.assertTrue(versions)
        self.assertEqual(list(ARTIFACT_IDS), versions)
        self.assertEqual(list(ARTIFACT_ID_STATES), versions)

    def test_tables_are_plain_dicts(self):
        """聚合出来的是真 dict（不是 Mapping、不是 ChainMap 视图、不是自定义类）。"""
        from atlas_runtime.contract.generated import ARTIFACT_IDS, ARTIFACT_ID_STATES, SCHEMA_IDS
        for table in (SCHEMA_IDS, ARTIFACT_IDS, ARTIFACT_ID_STATES):
            self.assertIs(type(table), dict)

    def test_generated_files_stay_below_the_line_limit(self):
        """分片与聚合器都在 800 行闸之下（仓库没有基线例外）。"""
        offenders = {}
        for directory, _dirs, names in os.walk(GENERATED_DIR):
            if "__pycache__" in directory:
                continue
            for name in names:
                if not name.endswith(".py"):
                    continue
                path = os.path.join(directory, name)
                with open(path, encoding="utf-8") as handle:
                    lines = sum(1 for _ in handle)
                if lines > MAX_LINES:
                    offenders[os.path.relpath(path, ROOT)] = lines
        self.assertEqual(offenders, {}, "生成物超过 %d 行：%s" % (MAX_LINES, offenders))

    def test_direct_script_entry_really_checks(self):
        """脚本自述的直跑入口必须真的比对：退出码 0 **且**有结论输出。

        没有 `__main__` 守卫时这条命令是空操作（退出码 0、无输出），只看退出码会漏。
        """
        proc = _check(script=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("[OK]", proc.stdout)

    def test_tool_entry_and_script_entry_agree(self):
        """`atlas tool` 入口与脚本直跑入口给出同一个结论。"""
        if not os.path.exists(ATLAS_BIN):
            self.skipTest("没有 %s；先 `cargo build --bin atlas`" % ATLAS_BIN)
        tool = _check(script=False)
        direct = _check(script=True)
        self.assertEqual(tool.returncode, 0, tool.stdout + tool.stderr)
        self.assertEqual(direct.returncode, 0, direct.stdout + direct.stderr)
        self.assertEqual(tool.stdout.strip(), direct.stdout.strip())


if __name__ == "__main__":
    unittest.main()
