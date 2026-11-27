"""PY-7 契约单一来源闸：Python 侧的 schema id 与字段清单必须来自 Rust 生成物。

设计依据：docs/DESIGN_IR_AND_PYTHON_STANDARD_20261101.md §3.2 PY-7 与 PROTOCOL §3。
这里检查的不是「版本号等于某个数」——那等于在测试里再抄一份来源——而是：

1. `atlas_runtime/contract/generated.py` 与 `atlas schema --list` 的当前输出逐字一致；
2. 生产树（`atlas_runtime` 非测试部分 + `python/`）不再出现 Rust 已登记的 `atlas.<kind>/<n>`
   字面量：当前版本查 `schema_id(kind)`，历史版本查 `artifact_id(名称, 版本)`；完全没有
   声明公共 schema 的位置必须能查到对应的类型。文件读写器也可以声明自己的磁盘格式。
3. 运行时读的产物 schema 就是生成的那份文件，不是手写副本；
4. 契约层没有闭合的单位名单（ATLAS.md §3 词表开放）。
"""
from __future__ import annotations

import json
import os
import subprocess
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_DEFAULT_BIN = os.path.join(ROOT, "target", "debug", "atlas.exe" if os.name == "nt" else "atlas")
if not os.path.exists(_DEFAULT_BIN):
    _FALLBACK_BIN = os.path.join(ROOT, ".atlas-bin", "atlas.exe" if os.name == "nt" else "atlas")
    if os.path.exists(_FALLBACK_BIN):
        _DEFAULT_BIN = _FALLBACK_BIN
ATLAS_BIN = os.environ.get("ATLAS_BIN", _DEFAULT_BIN)
GENERATED_MODULE = os.path.join(ROOT, "atlas_runtime", "contract", "generated", "__init__.py")

PYTHON_ROOTS = [os.path.join(ROOT, "atlas_runtime"), os.path.join(ROOT, "python")]
#: 生产树 = 上面两个根，但**不含测试目录**。测试里的 `"atlas.x/N"` 是**期望值**
#: （Rust 改了版本号时它变红，这正是人想知道的），不是第二份契约来源；因此单一来源
#: 禁令针对会真的把 id 写进产物的代码。见 docs/DESIGN_IR_AND_PYTHON_STANDARD_20261101.md PY-7。
PRODUCTION_ROOTS = list(PYTHON_ROOTS)
TEST_DIR_NAMES = {"tests", "fixtures"}


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _python_sources(exclude_dir: str, production_only: bool = False) -> list:
    """Python 树里的源文件（生成目录、`__pycache__` 除外；可只取生产树）。"""
    out = []
    for source_root in PYTHON_ROOTS:
        for directory, _subdirs, filenames in os.walk(source_root):
            if "__pycache__" in directory or os.path.realpath(directory).startswith(exclude_dir):
                continue
            if production_only and TEST_DIR_NAMES.intersection(
                    os.path.relpath(directory, ROOT).split(os.sep)):
                continue
            out.extend(os.path.join(directory, name)
                       for name in sorted(filenames) if name.endswith(".py"))
    return out


def _preceding_comments(lines: list, lineno: int, limit: int = 6) -> str:
    """命中行上方紧邻的注释块（`needs_rust_contract` 标记写在这里）。"""
    found, i, steps = [], lineno - 2, 0
    while i >= 0 and steps < limit:
        text = lines[i].strip()
        if not text:
            i, steps = i - 1, steps + 1
            continue
        if text.startswith("#"):
            found.append(text)
            i, steps = i - 1, steps + 1
            continue
        break
    return "\n".join(found)


class ContractSingleSourceTest(unittest.TestCase):
    def test_generated_module_matches_rust_registry(self):
        """重跑生成器的 --check：漂移就红（改 Rust 类型后必须重新生成）。"""
        if not os.path.exists(ATLAS_BIN):
            self.skipTest("没有 %s；先 `cargo build --bin atlas`" % ATLAS_BIN)
        proc = subprocess.run(
            [ATLAS_BIN, "tool", "gen_python_contract", "--check"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
            env=dict(os.environ, ATLAS_BIN=ATLAS_BIN),
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_contract_layer_has_no_self_declared_schema_ids(self):
        """全 Python 树：Rust 有来源的契约 id 一律不许写字面量。

        两类命中分别处置，避免「为了让闸变绿而把违例藏起来」：

        * id 在 Rust 注册表（当前 / 别名 / legacy）里 → **必须**查 `schema_id()` 或
          `artifact_id(名称, 版本)`；写字面量就是第二来源，Rust 改版本时 Python 会静默漂。
        * id 完全不在 Rust 里 → **也禁止**。这类 id 没有 schema 定义、没有闸门校验，
          挂上它只是假装存在一份契约。2026-11-02 之前允许挂 `needs_rust_contract` 登记，
          那 5 处已在同日清完（capability / evidence / error_status 改为镜像 Rust 的
          `CapabilityClaim` / `EvidenceReceipt` / `ComponentError`；plot 与
          synthetic_execution 的假 id 直接摘掉——它们没有任何读者）。
          现在连标记本身也是违例：登记缺口不等于收口。
        """
        import ast
        import re
        from atlas_runtime.contract.generated import ARTIFACT_IDS, SCHEMA_IDS

        pattern = re.compile(r'"atlas(?:\.[a-z_0-9]+)+/\d+"')

        def file_format_literals(source):
            """Locate format discriminators by their use in the file reader or writer."""
            positions = set()
            for node in ast.walk(ast.parse(source)):
                values = []
                if isinstance(node, ast.keyword) and node.arg == "format":
                    values = [node.value]
                elif isinstance(node, ast.Dict):
                    values = [v for k, v in zip(node.keys, node.values)
                              if isinstance(k, ast.Constant) and k.value == "format"]
                elif isinstance(node, ast.Compare):
                    key = node.left
                    if isinstance(key, ast.Subscript):
                        key = key.slice
                    elif (isinstance(key, ast.Call) and isinstance(key.func, ast.Attribute)
                          and key.func.attr == "get" and key.args):
                        key = key.args[0]
                    if isinstance(key, ast.Constant) and key.value == "format":
                        values = node.comparators
                positions.update((v.lineno, v.col_offset) for v in values if isinstance(v, ast.Constant))
            return positions

        owned = set(ARTIFACT_IDS.values()) | set(SCHEMA_IDS.values())
        generated = os.path.realpath(os.path.join(ROOT, "atlas_runtime", "contract", "generated"))
        drift, unowned, marked = [], [], []
        for path in _python_sources(generated, production_only=True):
            source = _read(path)
            lines = source.splitlines()
            formats = None
            for lineno, line in enumerate(lines, 1):
                for match in pattern.finditer(line):
                    hit = match.group()
                    location = "%s:%d %s" % (os.path.relpath(path, ROOT), lineno, hit)
                    if hit.strip('"') in owned:
                        drift.append(location)
                    else:
                        if formats is None:
                            formats = file_format_literals(source)
                        if (lineno, len(line[:match.start()].encode("utf8"))) not in formats:
                            unowned.append(location)
                if "needs_rust_contract" in line:
                    marked.append("%s:%d" % (os.path.relpath(path, ROOT), lineno))
        self.assertEqual(drift, [], "这些 id 在 Rust 注册表里，必须查生成表而不是写字面量：\n%s"
                         % "\n".join(drift))
        self.assertEqual(unowned, [],
                         "这些 id 在 Rust 注册表里根本不存在；Python 不该自造契约版本号：\n%s"
                         % "\n".join(unowned))
        self.assertEqual(marked, [],
                         "needs_rust_contract 只是登记缺口，不是收口；缺口清了，标记也该一起消失：\n%s"
                         % "\n".join(marked))
    def test_schema_ids_are_not_built_at_runtime(self):
        """禁止用拼接/格式化造**契约 id**：那种来源扫不到，也绕开了单一来源。

        只认 id 形状（`atlas.<名称>/<版本>`）的构造式。仓库里 `atlas.` 前缀还用于
        算子公开名（`atlas.<formula>`）和 schema 文件名（`atlas.<kind>.schema.json`），
        它们不是契约 id，不在本规则射程内。已知盲区：跨行动态拼装。
        """
        import re
        builders = (
            re.compile(r'"atlas\.[^"]*/%[sd]'),                  # "atlas.foo/%s"
            re.compile(r'\bf"atlas\.[^"]*/'),                    # f"atlas.{kind}/1"
            re.compile(r'"atlas\."\s*\+\s*\w+\s*\+\s*"[^"]*\d'),  # "atlas." + name + "/1"
        )
        generated = os.path.realpath(os.path.join(ROOT, "atlas_runtime", "contract", "generated"))
        hits = []
        for path in _python_sources(generated, production_only=True):
            for lineno, line in enumerate(_read(path).splitlines(), 1):
                if any(rule.search(line) for rule in builders):
                    hits.append("%s:%d %s" % (os.path.relpath(path, ROOT), lineno, line.strip()[:100]))
        self.assertEqual(hits, [], "契约 id 只能查生成表，不能在运行时拼出来：\n%s" % "\n".join(hits))

    def test_runtime_reads_generated_schema_not_hand_copy(self):
        import atlas_runtime.schema as layer
        for kind in layer.KINDS:
            schema = layer.load_schema(kind)
            expected = os.path.join(ROOT, "schemas", "atlas.%s.schema.json" % kind)
            self.assertTrue(os.path.exists(expected), "缺少生成的契约 %s" % expected)
            # 生成的 schema 没有 `$id`（版本由 Rust 注册表决定），手写的副本才有。
            self.assertNotIn("$id", schema, "%s 读到的仍像手写副本" % kind)
            self.assertEqual(layer.schema_version(kind), layer.ROOT_SCHEMA_IDS[kind])

    def test_bundle_contract_fields_come_from_generated_table(self):
        from atlas_runtime.contract import core, generated
        self.assertEqual(core.BUNDLE_SCHEMA, generated.SCHEMA_IDS["bundle"])
        self.assertEqual(core.SNAPSHOT_SCHEMA, generated.SCHEMA_IDS["snapshot"])
        with self.assertRaises(ValueError):
            core.check_contract("bundle", {"key": "x"})   # 缺必填字段必须抛，不补默认

    def test_generated_nested_shapes_include_runtime_definitions(self):
        from atlas_runtime.contract.generated import nested_shape

        self.assertIn("required", nested_shape("computation", "Uncertainty"))
        self.assertIn("properties", nested_shape("computation", "ValueIdentity"))
        self.assertIn("properties", nested_shape("computation", "NodePort"))

    def test_no_closed_unit_whitelist(self):
        """单位是开放词表（ATLAS.md §3）；契约层不得再维护允许名单。"""
        text = _read(os.path.join(ROOT, "atlas_runtime", "contract", "core.py"))
        self.assertNotIn("ALLOWED_UNITS =", text)

    def test_criterion_no_longer_declares_python_version(self):
        text = _read(os.path.join(ROOT, "atlas_runtime", "contract", "core.py"))
        self.assertNotIn("CRITERION_SCHEMA", text)


if __name__ == "__main__":
    unittest.main()
