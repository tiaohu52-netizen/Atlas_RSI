#!/usr/bin/env python3
"""从 `atlas schema --list` / `--versions` 生成 Python 侧的契约常量（设计 PY-7）。

为什么需要它：`atlas_runtime/contract/core.py` 以前自己写 `BUNDLE_SCHEMA = "atlas.bundle/1"`，
而 Rust 侧与 `python/atlas_worker.py` 都在发 `atlas.bundle/2` —— 同一份契约有两个来源并且
已经漂了一个大版本。PROTOCOL §3 规定契约层由类型生成，PY-7 规定 Python 不自定版本号、
不手写 schema。所以这里把**唯一来源**变成 `atlas` 二进制本身：

    atlas schema --list            # kind \t id \t family
    atlas schema --all --out DIR   # 每个 kind 的 JSON Schema

生成的模块带 `# py-generated` 标记（源码闸 PY-7 的豁免条件），人手不编辑；
`integration/tests/test_contract_generated.py` 会重新生成并比对，漂了就红。

产出布局（全部由本脚本写出，人手不编辑）：

    atlas_runtime/contract/generated/__init__.py           公开面（惰性形状表 + 访问器）
    atlas_runtime/contract/generated/schema_ids.py          SCHEMA_IDS 聚合器
    atlas_runtime/contract/generated/artifact_ids.py        ARTIFACT_IDS 聚合器
    atlas_runtime/contract/generated/artifact_states.py     ARTIFACT_ID_STATES 聚合器
    atlas_runtime/contract/generated/runtime_kinds.py       RUNTIME_KINDS
    atlas_runtime/contract/generated/contract_shape.json    kind -> 形状表（惰性读）
    atlas_runtime/contract/generated/_families/<family>.py  一个 family 一片的契约条目

分片规则（确定性，可复算）：

  * 切片单位 = Rust 注册表声明的 `family`；注册表没声明 family 的历史版本条目归入
    `unassigned` 片。三张表共用同一套 family 划分（`atlas schema --list` 的 family 集合
    是 `atlas schema --versions` 的真子集，差的就是那批未声明 family 的历史条目），
    所以分片树只建一次，不按表复制三遍。
  * 模块名 = family 名按固定规则规范化（`[^a-z0-9]+` 换 `_`，首字符是数字时前置 `_`）；
    规范化后必须互不冲突，撞名直接报错——不静默改名，否则两块数据会落进同一个文件。
  * 片内条目形如 `(序号, 键, 值)`：序号是条目在来源输出中的原始位置。聚合时按序号排序，
    因此三张表的键顺序与 `atlas schema --list` / `atlas schema --versions` 的输出逐项一致，
    与 family 的字典序无关。
  * 同一份来源输出生成的文件逐字节相同（`--check` 与 `test_contract_generated.py` 依赖这一点）。

用法（两条入口结论必须一致）::

    python3 scripts/gen_python_contract.py            # 重新生成 atlas_runtime/contract/generated/**
    python3 scripts/gen_python_contract.py --check    # 只比对，不写文件；漂移则退出码 1
    atlas tool gen_python_contract --check            # 同一条逻辑的 CLI 入口
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# 工具既被 `atlas tool` 当模块拉起，也被直接当脚本跑；后者没有仓库根在 sys.path 上，
# 这里自己补上（与 scripts/py_standard_gate.py 同一做法）。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas_runtime.tool_args import parse  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATLAS_BIN = os.environ.get("ATLAS_BIN", os.path.join(ROOT, "target", "debug", "atlas"))
OUT_MODULE = os.path.join(ROOT, "atlas_runtime", "contract", "generated", "__init__.py")
GENERATED_SCHEMA_DIR = os.path.join(ROOT, "schemas")
BANNER = "# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改"
ID_RE = re.compile(r"^atlas(\.[a-z_0-9]+)+/\d+$")

#: 分片子包（兄弟目录）：`generated/schema_ids.py` 与 `generated/schema_ids/` 不能共存，
#: 所以分片放进 `_families/`，三张表的聚合器留在原路径。
SHARD_PACKAGE = "_families"

#: 三张表：表名 -> 聚合器模块名。顺序固定（生成物逐字节可复算）。
TABLES = (
    ("SCHEMA_IDS", "schema_ids"),
    ("ARTIFACT_IDS", "artifact_ids"),
    ("ARTIFACT_ID_STATES", "artifact_states"),
)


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
        rows.append((name, version, schema_id, state, cells[4] if len(cells) > 4 else ""))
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


def shard_name(family: str) -> str:
    """family -> 分片模块名（确定性、可导入）。"""
    name = re.sub(r"[^a-z0-9]+", "_", family.strip().lower()).strip("_")
    if not name:
        return "unassigned"
    if name[0].isdigit():
        name = "_" + name
    return name


def shard_names(families: list) -> dict:
    """family -> 分片模块名；规范化撞名直接报错（两个 family 会写进同一个文件）。"""
    mapping, used = {}, {}
    for family in families:
        name = shard_name(family)
        if used.get(name, family) != family:
            raise SystemExit("family %r 与 %r 规范化成同一个分片模块 %r"
                             % (used[name], family, name))
        used[name] = family
        mapping[family] = name
    return mapping


def build_shards(schema_rows: list, version_rows: list) -> dict:
    """按 family 把两张来源输出切成三张表的条目。

    返回 {family: {表名: [(序号, 键源码, 值源码), ...]}}；序号是条目在来源输出里的位置，
    聚合时按它排序，键顺序就与来源输出逐项一致。
    """
    shards = {}

    def bucket(family: str) -> dict:
        return shards.setdefault(family, {table: [] for table, _module in TABLES})

    for ordinal, (kind, schema_id, family) in enumerate(schema_rows):
        bucket(family)["SCHEMA_IDS"].append(
            (ordinal, json.dumps(kind, ensure_ascii=False),
             json.dumps(schema_id, ensure_ascii=False)))
    for ordinal, (name, version, schema_id, state, family) in enumerate(version_rows):
        key = "(%s, %d)" % (json.dumps(name, ensure_ascii=False), version)
        target = bucket(family)
        target["ARTIFACT_IDS"].append(
            (ordinal, key, json.dumps(schema_id, ensure_ascii=False)))
        target["ARTIFACT_ID_STATES"].append(
            (ordinal, key, json.dumps(state, ensure_ascii=False)))
    return shards


def render_header() -> str:
    """`generated/__init__.py` 的头部：公开常量与子模块导入位。"""
    return "\n".join([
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
        'SOURCE_COMMAND = "atlas schema --list"',
        'VERSIONS_COMMAND = "atlas schema --versions"',
        "",
        "",
    ])


def render_tail() -> str:
    """`generated/__init__.py` 的尾部：惰性形状表与契约 id 访问器。"""
    return "\n".join([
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
        "    只有 Rust 注册表登记过的组合才取到值；没登记过抛 KeyError——不在 Python 拼",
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
        '    return list(SCHEMA_SHAPE[kind]["required"])',
        "",
        "",
        "def nested_shape(kind: str, definition: str) -> dict:",
        '    """Return the generated field shape for a Rust schema definition."""',
        '    return SCHEMA_SHAPE[kind]["definitions"][definition]',
        "",
    ])


def render_init() -> str:
    """`generated/__init__.py`：公开面。"""
    imports = (
        "from .schema_ids import SCHEMA_IDS\n"
        "from .artifact_ids import ARTIFACT_IDS\n"
        "from .artifact_states import ARTIFACT_ID_STATES\n"
        "from .runtime_kinds import RUNTIME_KINDS\n\n"
    )
    return render_header() + imports + render_tail()


def render_aggregator(table: str, module: str) -> str:
    """一张表的聚合器：把分片按序号合成一张真 dict。"""
    return "\n".join([
        BANNER,
        '"""%s 聚合器：把 %s/ 下按 family 切开的分片合成一张真 dict。' % (table, SHARD_PACKAGE),
        "",
        "键顺序 == 来源输出（`atlas schema --list` / `atlas schema --versions`）的顺序：",
        "分片条目带原始序号，%s/__init__.py 已按序号归并。" % SHARD_PACKAGE,
        '"""',
        "from __future__ import annotations",
        "",
        "from .%s import %s_ENTRIES" % (SHARD_PACKAGE, table),
        "",
        "%s = {key: value for _ordinal, key, value in %s_ENTRIES}" % (table, table),
        "",
    ])


def render_shard(family: str, entries: dict) -> str:
    """一个 family 的分片模块：三张表的条目都在这里。"""
    lines = [
        BANNER,
        '"""契约分片 · family=%s。' % (family if family else "（注册表未声明 family）"),
        "",
        "由 scripts/gen_python_contract.py 生成：一个 family 一片。",
        "条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；",
        "聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。",
        '"""',
        "from __future__ import annotations",
        "",
    ]
    for table, _module in TABLES:
        lines.append("%s_ENTRIES = (" % table)
        for ordinal, key, value in entries[table]:
            lines.append("    (%d, %s, %s)," % (ordinal, key, value))
        lines.append(")")
        lines.append("")
    return "\n".join(lines)


def render_shard_package(names: list) -> str:
    """分片子包的清单：把全部分片收拢成三张表（按序号归并）。"""
    lines = [
        BANNER,
        '"""契约分片清单：按 family 一族一片，这里把全部分片收拢成三张表。',
        "",
        "分片规则见 scripts/gen_python_contract.py 的模块文档：",
        "  * 切片单位 = 注册表声明的 family；未声明 family 的历史条目归入 `unassigned` 片。",
        "  * 模块名 = family 名按固定规则规范化，规范化后互不冲突。",
        "  * 片内条目带来源输出中的原始序号；下面按序号归并，",
        "    因此键顺序 == `atlas schema --list` / `atlas schema --versions` 的输出顺序。",
        '"""',
        "from __future__ import annotations",
        "",
    ]
    for name in names:
        lines.append("from . import %s as _%s" % (name, name))
    lines.append("")
    lines.append("#: 全部分片（按模块名排序；这个顺序不决定表的键顺序）。")
    lines.append("_SHARDS = (")
    for name in names:
        lines.append("    _%s," % name)
    lines.append(")")
    lines.append("")
    for table, _module in TABLES:
        lines.append("#: %s 的全部条目，按来源输出中的序号排序。" % table)
        lines.append("%s_ENTRIES = tuple(sorted(" % table)
        lines.append("    (entry for shard in _SHARDS for entry in shard.%s_ENTRIES)," % table)
        lines.append("    key=lambda entry: entry[0],")
        lines.append("))")
        lines.append("")
    return "\n".join(lines)


def render_runtime_kinds(shapes: dict) -> str:
    """RUNTIME_KINDS：有 Rust schema 快照的 kind。"""
    line = "RUNTIME_KINDS = {kind: kind for kind in %s}" % json.dumps(sorted(shapes), ensure_ascii=False)
    return BANNER + "\n" + line + "\n"

def build_files(schema_rows: list, version_rows: list, shapes: dict) -> dict:
    """生成器要写出的全部文件：相对输出目录的路径 -> 文件内容。"""
    shards = build_shards(schema_rows, version_rows)
    names = shard_names(sorted(shards))
    files = {
        "__init__.py": render_init(),
        "runtime_kinds.py": render_runtime_kinds(shapes),
        "%s/__init__.py" % SHARD_PACKAGE: render_shard_package(sorted(names.values())),
    }
    for _table, module in TABLES:
        files["%s.py" % module] = render_aggregator(_table, module)
    for family in sorted(shards):
        files["%s/%s.py" % (SHARD_PACKAGE, names[family])] = render_shard(family, shards[family])
    return files


def stale_shards(out_dir: str, files: dict) -> list:
    """分片目录里生成器不再产出的文件（死分片：留着会让树与来源输出不一致）。"""
    shard_dir = os.path.join(out_dir, SHARD_PACKAGE)
    if not os.path.isdir(shard_dir):
        return []
    expected = {os.path.basename(name) for name in files
                if name.startswith(SHARD_PACKAGE + "/")}
    return sorted(name for name in os.listdir(shard_dir)
                  if name.endswith(".py") and name not in expected)


def prune_shards(out_dir: str, files: dict) -> list:
    """删掉生成器不再产出的分片文件（只动生成器自己的分片目录）。"""
    removed = []
    for name in stale_shards(out_dir, files):
        os.remove(os.path.join(out_dir, SHARD_PACKAGE, name))
        removed.append(name)
    return removed


def main(argv=None) -> int:
    args = parse("gen_python_contract", argv)
    schema_rows = schema_ids()
    version_rows = versioned_ids()
    shapes = requirements(schema_rows)
    out_path = args.out if args.out.is_absolute() else os.path.join(ROOT, str(args.out))
    out_dir = os.path.dirname(out_path)
    files = build_files(schema_rows, version_rows, shapes)
    shape_text = json.dumps(shapes, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    shape_path = os.path.join(out_dir, "contract_shape.json")
    if args.check:
        for name in sorted(files):
            path = os.path.join(out_dir, name)
            if not os.path.exists(path):
                print("[生成漂移] %s 不存在" % path)
                return 1
            with open(path, encoding="utf-8") as fh:
                if fh.read() != files[name]:
                    print("[生成漂移] %s 与 `atlas schema --list` 的当前输出不一致；"
                          "重跑 scripts/gen_python_contract.py" % path)
                    return 1
        stale = stale_shards(out_dir, files)
        if stale:
            print("[生成漂移] %s/ 下有生成器不再产出的分片：%s；重跑 scripts/gen_python_contract.py"
                  % (SHARD_PACKAGE, ", ".join(stale)))
            return 1
        if not os.path.exists(shape_path) or open(shape_path, encoding="utf-8").read() != shape_text:
            print("[生成漂移] %s 与生成的 JSON Schema 不一致；重跑生成器" % shape_path)
            return 1
        print("[OK] 生成契约与 Rust 注册表一致（%d 个 kind）" % len(schema_rows))
        return 0
    for name in sorted(files):
        path = os.path.join(out_dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(files[name])
    with open(shape_path, "w", encoding="utf-8") as fh:
        fh.write(shape_text)
    removed = prune_shards(out_dir, files)
    shard_count = sum(1 for name in files
                      if name.startswith(SHARD_PACKAGE + "/")
                      and name != SHARD_PACKAGE + "/__init__.py")
    print("已写 %s（%d 个 kind，%d 个导出形状，%d 个分片）"
          % (args.out, len(schema_rows), len(shapes), shard_count))
    if removed:
        print("已删除不再产出的分片：%s" % ", ".join(removed))
    return 0


if __name__ == "__main__":
    # 直跑入口：`python3 scripts/gen_python_contract.py --check` 必须真的比对，
    # 不能像以前那样跑完什么也不做（`atlas tool` 走的是同一条 main，两条入口结论一致）。
    raise SystemExit(main(sys.argv[1:]))
