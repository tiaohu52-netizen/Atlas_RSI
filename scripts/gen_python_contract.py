#!/usr/bin/env python3
"""从 `atlas schema --list` / `--all --out` 生成 Python 侧的契约常量（设计 PY-7）。

为什么需要它：`atlas_runtime/contract/core.py` 以前自己写 `BUNDLE_SCHEMA = "atlas.bundle/1"`，
而 Rust 侧与 `python/atlas_worker.py` 都在发 `atlas.bundle/2` —— 同一份契约有两个来源并且
已经漂了一个大版本。PROTOCOL §3 规定契约层由类型生成，PY-7 规定 Python 不自定版本号、
不手写 schema。所以这里把**唯一来源**变成 `atlas` 二进制本身：

    atlas schema --list            # kind \t id \t family
    atlas schema --all --out DIR   # 每个 kind 的 JSON Schema

生成的模块带 `# py-generated` 标记（源码闸 PY-7 的豁免条件），人手不编辑；
`integration/tests/test_contract_generated.py` 会重新生成并比对，漂了就红。

用法::

    python3 scripts/gen_python_contract.py            # 写 atlas_runtime/contract/generated.py
    python3 scripts/gen_python_contract.py --check    # 只比对，不写文件；漂移则退出码 1
"""
from __future__ import annotations
from atlas_runtime.tool_args import parse

import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATLAS_BIN = os.environ.get("ATLAS_BIN", os.path.join(ROOT, "target", "debug", "atlas"))
OUT_MODULE = os.path.join(ROOT, "atlas_runtime", "contract", "generated", "__init__.py")
GENERATED_SCHEMA_DIR = os.path.join(ROOT, "schemas")
BANNER = "# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改"
ID_RE = re.compile(r"^atlas(\.[a-z_0-9]+)+/\d+$")
def run(args: list) -> str:
    if not os.path.exists(ATLAS_BIN):
        raise SystemExit(
            "找不到 %s；先 `source env.sh && cargo build --bin atlas`，或用 ATLAS_BIN 指定路径" % ATLAS_BIN
        )
    proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit("`%s` 失败（exit %d）：%s" % (" ".join(args), proc.returncode, proc.stderr.strip()))
    return proc.stdout


def schema_ids() -> list:
    """`atlas schema --list` 的 TSV 行：kind, id, family。"""
    rows = []
    for line in run([ATLAS_BIN, "schema", "--list"]).splitlines():
        cells = [c.strip() for c in line.split("\t")]
        if len(cells) < 2 or not ID_RE.match(cells[1]):
            continue
        rows.append((cells[0], cells[1], cells[2] if len(cells) > 2 else ""))
    if not rows:
        raise SystemExit("`atlas schema --list` 没有给出任何 `atlas.*/N` 契约 id")
    return rows


def versioned_ids() -> list:
    """`atlas schema --versions` 的 TSV 行：name, version, id, state, family。

    这是 PY-7 的另一半：Python 侧要读写**特定版本**的产物（旧声明、旧 bundle），
    但不许自己写 `atlas.x/N` 字面量。Rust 把「当前 / 别名 / legacy」三个来源合成
    一张按版本寻址的表，Python 只能查得到 Rust 登记过的组合。
    """
    rows = []
    for line in run([ATLAS_BIN, "schema", "--versions"]).splitlines():
        cells = [c.strip() for c in line.split("\t")]
        if len(cells) < 4 or not ID_RE.match(cells[2]):
            continue
        name, version, schema_id, state = cells[0], int(cells[1]), cells[2], cells[3]
        if schema_id != "atlas.%s/%d" % (name, version):
            raise SystemExit("Rust 导出的版本表自相矛盾：%r 拼不回 %r" % (schema_id, name))
        rows.append((name, version, schema_id, state))
    if not rows:
        raise SystemExit("`atlas schema --versions` 没有给出任何可寻址的契约 id")
    return rows


def requirements(rows: list) -> dict:
    """每个 kind 的 required 字段与顶层属性名，取自 `atlas schema --all --out` 生成的文件。

    这些是 Python 侧校验的依据：**不**再从 `atlas_runtime/schema/*.schema.json` 读手写副本。
    """
    with tempfile.TemporaryDirectory() as tmp:
        run([ATLAS_BIN, "schema", "--all", "--out", tmp])
        out = {}
        for kind, _sid, _family in rows:
            path = os.path.join(tmp, "atlas.%s.schema.json" % kind)
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as fh:
                doc = json.load(fh)
            out[kind] = {
                "title": doc.get("title", ""),
                "required": sorted(doc.get("required") or []),
                "properties": sorted((doc.get("properties") or {}).keys()),
                "definitions": {
                    name: {
                        "required": sorted(definition.get("required") or []),
                        "properties": sorted((definition.get("properties") or {}).keys()),
                    }
                    for name, definition in sorted((doc.get("definitions") or {}).items())
                },
            }
    return out


def render(rows: list, req: dict, versions: list) -> str:
    lines = [
        BANNER,
        '"""生成契约：schema id、required 字段与顶层属性名（唯一来源 = `atlas` 二进制）。',
        "",
        "契约来自 Rust 类型，由 `atlas schema` 导出。修改类型后重新生成 Python 定义。",
        "PY-7（Python 不手写 schema、不自定版本号）。改契约请改 Rust 类型并重新生成，不要改本文件。",
        '"""',
        "from __future__ import annotations",
        "",
        "import json",
        "import os",
        "",
        "SOURCE_COMMAND = \"atlas schema --list\"",
        "VERSIONS_COMMAND = \"atlas schema --versions\"",
        "",
        "#: kind -> schema id（如 bundle -> atlas.bundle/2）。版本号不在 Python 侧决定。",
        "SCHEMA_IDS = {",
    ]
    for kind, sid, family in rows:
        lines.append('    "%s": "%s",  # family=%s' % (kind, sid, family))
    lines += [
        "}",
        "",
        "#: (名称, 版本) -> schema id。三个来源全在 Rust 注册表里：`current`（注册表当前",
        "#: 版本）、`alias`（拥有该类型的 crate 仍承认的历史版本）、`legacy`（已识别但没有",
        "#: Rust 类型契约的旧格式）。Python 读写特定版本只查这张表——PY-7 禁止字面量。",
        "ARTIFACT_IDS = {",
    ]
    for name, version, sid, state in versions:
        lines.append('    ("%s", %d): "%s",  # state=%s' % (name, version, sid, state))
    lines += [
        "}",
        "",
        "#: (名称, 版本) -> 来源档位（诊断用：区分当前/别名/legacy）。",
        "ARTIFACT_ID_STATES = {",
    ]
    for name, version, _sid, state in versions:
        lines.append('    ("%s", %d): "%s",' % (name, version, state))
    lines += [
        "}",
        "",
        "#: 有 Rust schema 快照的 kind；运行时校验能力从这些快照自动导出。",
        "RUNTIME_KINDS = {kind: kind for kind in %s}" % json.dumps(sorted(req), ensure_ascii=False),
        "",
        "#: kind -> {title, required, properties} 的表放在同目录的 contract_shape.json 里，",
        "#: 不内联成 3000 行 Python 字面量（PY-10 针对的是人写的巨石文件，生成物也不该",
        "#: 把数据当代码塞进模块）。加载是惰性的：不查形状就不读那个文件。",
        'SHAPE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "contract_shape.json")',
        "",
        "_shape_cache = None",
        "",
        "",
        "def _shape_table():",
        '    """惰性加载生成的形状表。"""',
        "    global _shape_cache",
        "    if _shape_cache is None:",
        "        with open(SHAPE_FILE, encoding='utf-8') as handle:",
        "            _shape_cache = json.load(handle)",
        "    return _shape_cache",
        "",
        "",
        "class _ShapeTable(dict):",
        '    """向后兼容 `SCHEMA_SHAPE[kind]` 的写法，但数据来自 JSON 文件。"""',
        "",
        "    def __getitem__(self, key):",
        "        return _shape_table()[key]",
        "",
        "    def get(self, key, default=None):",
        "        return _shape_table().get(key, default)",
        "",
        "    def __contains__(self, key):",
        "        return key in _shape_table()",
        "",
        "    def __iter__(self):",
        "        return iter(_shape_table())",
        "",
        "    def keys(self):",
        "        return _shape_table().keys()",
        "",
        "    def items(self):",
        "        return _shape_table().items()",
        "",
        "",
        "SCHEMA_SHAPE = _ShapeTable()",
        "",
        "",
        "def schema_id(kind: str) -> str:",
        '    """这个 kind 的契约 id；未知 kind 抛 KeyError（不返回默认值，也不猜版本）。"""',
        "    return SCHEMA_IDS[kind]",
        "",
        "",
        "def artifact_id(name: str, version: int) -> str:",
        '    """按 (名称, 版本) 取契约 id。',
        "",
        '    只有 Rust 注册表登记过的组合才取到值；没登记过抛 KeyError——不在 Python 拼',
        '    `atlas.<name>/<version>`，也不把未知折成当前版本。',
        '    """',
        "    return ARTIFACT_IDS[(name, version)]",
        "",
        "",
        "def kind_for_schema(schema: str) -> str:",
        '    """契约 id -> kind；不在注册表里的 id 抛 KeyError。"""',
        "    for known, sid in SCHEMA_IDS.items():",
        "        if sid == schema:",
        "            return known",
        '    raise KeyError("未知契约 id %r" % schema)',
        "",
        "",
        "def required_fields(kind: str) -> list:",
        '    """生成 schema 声明的必填字段；没有该 kind 的形状时抛 KeyError。"""',
        "    return list(SCHEMA_SHAPE[kind][\"required\"])",
        "",
        "",
        "def nested_shape(kind: str, definition: str) -> dict:",
        '    """Return the generated field shape for a Rust schema definition."""',
        '    return SCHEMA_SHAPE[kind]["definitions"][definition]',
        "",
    ]
    return "\n".join(lines)


def split_generated(text: str) -> dict:
    """Split the rendered module into small, importable generated modules.

    The data dictionaries are the only large parts; keeping them in sibling
    modules leaves `__init__.py` as a small aggregator and keeps every generated
    file below the repository's 800-line hard limit.
    """
    def block(marker: str) -> str:
        start = text.index(marker)
        end = text.index("\n}\n", start) + 3
        return text[start:end]

    header = text[:text.index("#: kind -> schema id")]
    runtime_start = text.index("RUNTIME_KINDS = ")
    runtime_end = text.index("\n", runtime_start) + 1
    runtime_line = text[runtime_start:runtime_end].rstrip("\n")
    tail = text[runtime_end:]
    imports = (
        "from .schema_ids import SCHEMA_IDS\n"
        "from .artifact_ids import ARTIFACT_IDS\n"
        "from .artifact_states import ARTIFACT_ID_STATES\n"
        "from .runtime_kinds import RUNTIME_KINDS\n\n"
    )
    return {
        "__init__.py": header + imports + tail,
        "schema_ids.py": BANNER + "\n" + block("SCHEMA_IDS = {") + "\n",
        "artifact_ids.py": BANNER + "\n" + block("ARTIFACT_IDS = {") + "\n",
        "artifact_states.py": BANNER + "\n" + block("ARTIFACT_ID_STATES = {") + "\n",
        "runtime_kinds.py": BANNER + "\n" + runtime_line + "\n",
    }


def main(argv=None) -> int:
    args = parse("gen_python_contract", argv)
    rows = schema_ids()
    shapes = requirements(rows)
    text = render(rows, shapes, versioned_ids())
    files = split_generated(text)
    out_dir = os.path.dirname(args.out)
    paths = {name: os.path.join(out_dir, name) for name in files}
    shape_path = os.path.join(out_dir, "contract_shape.json")
    shape_text = json.dumps(shapes, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    if args.check:
        for name, path in paths.items():
            if not os.path.exists(path):
                print("[生成漂移] %s 不存在" % path)
                return 1
            with open(path, encoding="utf-8") as fh:
                if fh.read() != files[name]:
                    print("[生成漂移] %s 与 `atlas schema --list` 的当前输出不一致；重跑 scripts/gen_python_contract.py" % path)
                    return 1
        if not os.path.exists(shape_path) or open(shape_path, encoding="utf-8").read() != shape_text:
            print("[生成漂移] %s 与生成的 JSON Schema 不一致；重跑生成器" % shape_path)
            return 1
        print("[OK] 生成契约与 Rust 注册表一致（%d 个 kind）" % len(rows))
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name, path in paths.items():
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(files[name])
    with open(shape_path, "w", encoding="utf-8") as fh:
        fh.write(shape_text)
    print("已写 %s（%d 个 kind，%d 个导出形状）" % (args.out, len(rows), len(shapes)))
    return 0
