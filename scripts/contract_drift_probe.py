#!/usr/bin/env python3
"""只读契约漂移探针：一次判定「Rust 注册表 / Python 生成契约 / schemas 快照」是否一致。

为什么需要它（W160 审计 §5）：scripts/gen_python_contract.py --check 只比 Python 生成物
atlas_runtime/contract/generated/**；Python 运行时真正用来校验的类型却来自 schemas/**。
Rust 字段类型、format、enum、pattern、additionalProperties、description 的改动完全不进
Python 生成物，所以「改了 Rust 类型、没重导 schemas」会让 --check 全绿，而运行时拿着旧契约。
本探针把两份产物对着同一个二进制各复算一遍，并把生成器里四类静默漏面变成可报项：

  * 注册表行被 ID_RE 过滤后静默消失（W160 §2-C）；
  * 某 kind 在 --list 里、但 --all 没导出，requirements() 直接 continue（§2-D）；
  * definitions 改名 $defs 后嵌套形状被静默清空（§2-E）；
  * 生成目录里多出生成器不会产出的文件（§2-F，--check 抓不到根目录多文件、分片目录多非 .py）。

只读：不写树内任何文件；atlas schema --all 只写到进程临时目录（--out）。不编译、不占
/tmp/atlas-cargo.lock、不启动驻留进程，也不调用无参 atlas schema --all。

退出码（严格；「无法验证」绝不返回 0）::

    0  两份产物都与当前二进制一致，且没有结构性漏面
    1  发现漂移；stdout 的 drift 每项点名 class + 文件/kind + 字段
    2  无法验证：缺二进制 / 缺 generated 或 schemas 目录 / atlas 子命令失败 / 读文件失败，
       或显式 --require-fresh 且二进制比源码旧

输出：stdout 一行 JSON（可机读）；stderr 摘要（人读）。stdout 只有 JSON。

入口（PY-8）：按 scripts/ 下可运行脚本的既有约定，本文件持有
    if __name__ == "__main__": raise SystemExit(main(sys.argv[1:]))
（与 scripts/gen_python_contract.py 的直跑入口同式；PY-8 的强制集只有 PY-9，scripts/ 的
工具脚本一直以脚本自身为入口）。本脚本不 import argparse、不注册 atlas tool 子命令，
所以没有第二个 CLI 面；入口就是本文件。
"""
from __future__ import annotations

import sys

# 树内不许留 __pycache__：即使调用方没带 -B，本进程的 import 也不写字节码。
sys.dont_write_bytecode = True

import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import traceback
from pathlib import Path

CLEAN = 0
DRIFT = 1
UNVERIFIABLE = 2

PROBE_ROOT = Path(__file__).resolve().parents[1]
GENERATED = Path("atlas_runtime") / "contract" / "generated"
SCHEMAS = Path("schemas")
SHARD_DIR = "_families"
SHAPE_FILE = "contract_shape.json"

#: schemas/ 里唯一不属于注册表的快照：atlas.plan/1 的校验器在 atlas-flow（手写逻辑），
#: 不在 atlas-registry。依据见 crates/atlas-cli/tests/schema_snapshot.rs 的 plan_schema_file()。
PLAN_SNAPSHOT = "atlas.plan.schema.json"

#: 二进制新鲜度的源码面（启发式；mtime 只能提示「可能旧」，不能证明缺哪条改动）。
LOCKFILES = ("Cargo.toml", "Cargo.lock")


def load_generator():
    """把生成器当库加载：渲染与比对复用它的函数，不复制第二份生成规则。"""
    path = PROBE_ROOT / "scripts" / "gen_python_contract.py"
    if not path.is_file():
        raise FileNotFoundError("找不到生成器 %s" % path)
    spec = importlib.util.spec_from_file_location("_atlas_gen_python_contract", str(path))
    if spec is None or spec.loader is None:
        raise ImportError("无法加载 %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clip(text, limit=80):
    """单行摘要：去掉行尾，过长截断（只用于人读的 detail）。"""
    text = text.rstrip("\n")
    return text if len(text) <= limit else text[:limit] + "..."


def short(value, limit=160):
    """JSON 值的一行摘要。"""
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "..."


def json_pointer_diff(expected, actual, pointer=""):
    """两棵 JSON 的第一处差异：返回 (JSON pointer, 注册表值, 快照值)；相同返回 None。"""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual), key=str):
            token = str(key).replace("~", "~0").replace("/", "~1")
            child = pointer + "/" + token
            if key not in expected:
                return child, "<missing>", short(actual[key])
            if key not in actual:
                return child, short(expected[key]), "<missing>"
            found = json_pointer_diff(expected[key], actual[key], child)
            if found:
                return found
        return None
    if isinstance(expected, list) and isinstance(actual, list):
        for index in range(min(len(expected), len(actual))):
            if expected[index] == actual[index]:
                continue
            # 单个插入/删除：按剩余片段对齐，点名到元素，而不是只报长度
            if expected[index + 1:] == actual[index:]:
                return pointer + "/" + str(index), short(expected[index]), "<missing>"
            if expected[index:] == actual[index + 1:]:
                return pointer + "/" + str(index), "<missing>", short(actual[index])
            return pointer + "/" + str(index), short(expected[index]), short(actual[index])
        if len(expected) != len(actual):
            index = min(len(expected), len(actual))
            return (pointer + "/" + str(index),
                    short(expected[index]) if index < len(expected) else "<end>",
                    short(actual[index]) if index < len(actual) else "<end>")
        return None
    if type(expected) is not type(actual) or expected != actual:
        return pointer, short(expected), short(actual)
    return None


def first_diff_line(expected, actual):
    """文本的第一处不同：返回 (行号, 期望行, 实际行)；相同返回 None。"""
    left = expected.splitlines(keepends=True)
    right = actual.splitlines(keepends=True)
    for index, (left_line, right_line) in enumerate(zip(left, right)):
        if left_line != right_line:
            return index + 1, left_line, right_line
    if len(left) != len(right):
        index = min(len(left), len(right))
        return (index + 1,
                left[index] if index < len(left) else "<缺行>",
                right[index] if index < len(right) else "<缺行>")
    return None


def newest_source(root):
    """root 下最新的 Rust / 构建输入：返回 (path, mtime)；没有返回 (None, 0.0)。"""
    best_path, best_mtime = None, 0.0
    for name in LOCKFILES:
        path = root / name
        if path.is_file():
            mtime = path.stat().st_mtime
            if mtime > best_mtime:
                best_path, best_mtime = path, mtime
    crate_dir = root / "crates"
    if crate_dir.is_dir():
        for path in crate_dir.glob("*/Cargo.toml"):
            mtime = path.stat().st_mtime
            if mtime > best_mtime:
                best_path, best_mtime = path, mtime
        for path in crate_dir.rglob("*.rs"):
            if "src" not in path.parts:
                continue
            mtime = path.stat().st_mtime
            if mtime > best_mtime:
                best_path, best_mtime = path, mtime
    return best_path, best_mtime


def default_binary(root):
    name = "atlas.exe" if os.name == "nt" else "atlas"
    path = root / "target" / "debug" / name
    return path


class Probe:
    """一次只读检查的完整状态：判据各自记账，不短路。"""

    def __init__(self, root, atlas_bin, require_fresh):
        self.root = root
        self.atlas_bin = atlas_bin
        self.require_fresh = require_fresh
        self.gen = None
        self.drift = []
        self.unverifiable = []
        self.warnings = []
        self.checked = {}
        self.binary = {"path": str(atlas_bin)}
        self.binary_ok = False
        self.registry_ok = False
        self.kinds = []
        self.version_rows = []
        self.shapes = {}
        self.files = {}
        self.shape_text = ""
        self.exports = {}
        self.export_dir = None

    def note_drift(self, cls, path, detail, field=None):
        item = {"class": cls, "path": path, "detail": detail}
        if field is not None:
            item["field"] = field
        self.drift.append(item)

    def note_unverifiable(self, cls, path, detail):
        self.unverifiable.append({"class": cls, "path": path, "detail": detail})

    def run_atlas(self, args, timeout=300):
        return subprocess.run(
            [str(self.atlas_bin)] + list(args),
            cwd=str(self.root), capture_output=True, text=True, encoding="utf-8",
            timeout=timeout, env=dict(os.environ, ATLAS_ROOT=str(self.root)),
        )

    # ---------------------------------------------------------------- 输入

    def check_inputs(self):
        """必需输入先一次报全：缺任何一项都只能是 2，不能是 0。"""
        if not self.root.is_dir():
            self.note_unverifiable("root-missing", str(self.root), "被检查的树不存在")
        if not (self.root / GENERATED).is_dir():
            self.note_unverifiable("generated-missing", GENERATED.as_posix(),
                                   "找不到生成契约目录；先跑 scripts/gen_python_contract.py，或确认 --root")
        if not (self.root / SCHEMAS).is_dir():
            self.note_unverifiable("schemas-missing", SCHEMAS.as_posix(),
                                   "找不到 schemas 快照目录；它由 atlas schema --all --out schemas 生成")
        if self.atlas_bin is None or not self.atlas_bin.is_file():
            self.note_unverifiable("binary-missing", "target/debug/atlas",
                                   "没有已构建的二进制；先 cargo build -p atlas-cli --bins，或用 --atlas-bin 指定")
            return
        resolved = self.atlas_bin.resolve()
        stat = resolved.stat()
        self.binary.update({"realpath": str(resolved), "size": stat.st_size, "mtime": stat.st_mtime})
        inside = False
        for anchor in ("target", ".atlas-bin"):
            base = (self.root / anchor).resolve()
            if resolved.is_relative_to(base):
                inside = True
                break
        if not inside:
            self.warnings.append({"class": "binary-foreign", "path": str(resolved),
                                  "detail": "--atlas-bin 指向被检查树之外；结论只对这个二进制成立"})
        self.binary_ok = True

    def collect_registry(self):
        """三个只读 atlas 子命令 + 生成器的形状构造；任一失败都记 2 并停止后续采集。"""
        proc = self.run_atlas(["schema", "--list"])
        if proc.returncode != 0:
            self.note_unverifiable("atlas-failed", "atlas schema --list",
                                   (proc.stderr or proc.stdout).strip()[:400])
            return
        raw_lines = [line for line in proc.stdout.splitlines() if line.strip()]
        id_re = self.gen.ID_RE
        rows, unparsed = [], []
        for line in raw_lines:
            cells = [cell.strip() for cell in line.split("\t")]
            if len(cells) < 2 or not id_re.match(cells[1]):
                unparsed.append(line)
                continue
            rows.append((cells[0], cells[1], cells[2] if len(cells) > 2 else ""))
        self.checked["registry_rows_raw"] = len(raw_lines)
        self.checked["kinds"] = len(rows)
        for line in unparsed:
            self.note_drift("registry-unparsed", "atlas schema --list",
                            "非空行未被 ID_RE 接受，生成器会静默丢弃：%s" % clip(line, 120),
                            field="row")
        if not rows:
            self.note_unverifiable("registry-empty", "atlas schema --list",
                                   "没有解析出任何 atlas.*/N 契约 id")
            return
        self.kinds = [row[0] for row in rows]

        proc = self.run_atlas(["schema", "--versions"])
        if proc.returncode != 0:
            self.note_unverifiable("atlas-failed", "atlas schema --versions",
                                   (proc.stderr or proc.stdout).strip()[:400])
            return
        version_lines = [line for line in proc.stdout.splitlines() if line.strip()]
        version_rows, version_unparsed = [], []
        for line in version_lines:
            cells = [cell.strip() for cell in line.split("\t")]
            if len(cells) < 4 or not id_re.match(cells[2]):
                version_unparsed.append(line)
                continue
            try:
                version = int(cells[1])
            except ValueError:
                version_unparsed.append(line)
                continue
            if cells[2] != "atlas.%s/%d" % (cells[0], version):
                self.note_drift("registry-versions-inconsistent", "atlas schema --versions",
                                "id %s 拼不回 name/version %s/%d" % (cells[2], cells[0], version))
            version_rows.append((cells[0], version, cells[2], cells[3],
                                 cells[4] if len(cells) > 4 else ""))
        self.checked["versions_rows_raw"] = len(version_lines)
        self.checked["versions"] = len(version_rows)
        for line in version_unparsed:
            self.note_drift("registry-unparsed", "atlas schema --versions",
                            "非空行未被 ID_RE 接受，生成器会静默丢弃：%s" % clip(line, 120),
                            field="row")
        if not version_rows:
            self.note_unverifiable("versions-empty", "atlas schema --versions",
                                   "没有解析出任何可寻址的契约 id")
            return
        self.version_rows = version_rows

        # 导出只落到进程临时目录，绝不写树内 schemas/。
        self.export_dir = tempfile.mkdtemp(prefix="atlas-contract-probe-")
        proc = self.run_atlas(["schema", "--all", "--out", self.export_dir])
        if proc.returncode != 0:
            self.note_unverifiable("atlas-failed", "atlas schema --all",
                                   (proc.stderr or proc.stdout).strip()[:400])
            return
        self.exports = {path.name: path for path in Path(self.export_dir).iterdir()
                        if path.is_file() and path.suffix == ".json"}
        self.checked["exported_schemas"] = len(self.exports)
        if not self.exports:
            self.note_unverifiable("schema-export-empty", "atlas schema --all",
                                   "导出目录里没有任何 .json")
            return

        # 形状与期望文件复用生成器自己的函数：只有一份生成规则。
        self.gen.ROOT = str(self.root)
        self.gen.ATLAS_BIN = str(self.atlas_bin)
        try:
            self.shapes = self.gen.requirements(rows)
            self.files = self.gen.build_files(rows, version_rows, self.shapes)
        except SystemExit as exc:
            self.note_unverifiable("generator-input-failed", "scripts/gen_python_contract.py",
                                   str(exc)[:400])
            return
        # 与 gen_python_contract.py 的 main() 是同一个表达式（它没有抽成函数）。
        self.shape_text = json.dumps(self.shapes, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
        self.checked["generated_files_expected"] = len(self.files) + 1
        self.registry_ok = True

    # ---------------------------------------------------------------- 判据

    def judge_contract(self):
        """P1：生成契约逐文件逐字节 == 当前注册表上的重新渲染（同 --check，但点名行）。"""
        if not self.files or not (self.root / GENERATED).is_dir():
            return
        gdir = self.root / GENERATED
        for name in sorted(self.files):
            path = gdir / name
            rel = (GENERATED / name).as_posix()
            if not path.is_file():
                self.note_drift("contract-missing", rel,
                                "生成器应产出这个文件；重跑 scripts/gen_python_contract.py")
                continue
            expected = self.files[name]
            actual = path.read_text(encoding="utf-8")
            if actual == expected:
                continue
            diff = first_diff_line(expected, actual)
            if diff is None:
                self.note_drift("contract-content", rel,
                                "内容不同但无法逐行定位（可能是行尾差异）")
            else:
                line, expected_line, actual_line = diff
                self.note_drift("contract-content", rel,
                                "首处不同在第 %d 行：期望 %r，实际 %r"
                                % (line, clip(expected_line), clip(actual_line)),
                                field="line %d" % line)
        shape_rel = (GENERATED / SHAPE_FILE).as_posix()
        shape_path = gdir / SHAPE_FILE
        if not shape_path.is_file():
            self.note_drift("contract-missing", shape_rel,
                            "生成器应产出 contract_shape.json；重跑 scripts/gen_python_contract.py")
            return
        actual_shape = shape_path.read_text(encoding="utf-8")
        if actual_shape == self.shape_text:
            return
        try:
            document = json.loads(actual_shape)
        except ValueError as exc:
            self.note_drift("contract-content", shape_rel, "不是合法 JSON：%s" % exc)
            return
        diff = json_pointer_diff(self.shapes, document)
        if diff is None:
            self.note_drift("contract-content", shape_rel,
                            "字节不同但 JSON 语义相同（缩进/键序/转义）")
        else:
            pointer, expected_value, actual_value = diff
            self.note_drift("contract-content", shape_rel,
                            "与当前 --all 导出不一致：首个不同字段 %s（期望 %s，实际 %s）"
                            % (pointer, expected_value, actual_value), field=pointer)

    def judge_extras(self):
        """P2：生成目录的文件集合必须精确（补 §2-F 的 --check 漏面）。"""
        gdir = self.root / GENERATED
        if not self.files or not gdir.is_dir():
            return  # 没采集到注册表就不能把全部文件误报成 extra
        expected_root = {name for name in self.files if "/" not in name} | {SHAPE_FILE}
        for child in sorted(gdir.iterdir()):
            if child.name == SHARD_DIR:
                if child.is_dir():
                    continue
                self.note_drift("generated-extra", (GENERATED / child.name).as_posix(),
                                "分片目录位置被一个文件占用")
                continue
            if child.name == "__pycache__":
                continue
            if child.name not in expected_root or child.is_dir():
                self.note_drift("generated-extra", (GENERATED / child.name).as_posix(),
                                "生成目录根多出生成器不会产出的条目")
        shard_dir = gdir / SHARD_DIR
        expected_shards = {Path(name).name for name in self.files
                           if name.startswith(SHARD_DIR + "/")}
        if shard_dir.is_dir():
            for child in sorted(shard_dir.iterdir()):
                if child.name == "__pycache__":
                    continue
                if child.name not in expected_shards:
                    self.note_drift("generated-extra",
                                    (GENERATED / SHARD_DIR / child.name).as_posix(),
                                    "分片目录多出生成器不会产出的条目（--check 只扫多余 .py）")
        self.checked["generated_files_actual"] = sum(
            1 for path in gdir.rglob("*") if path.is_file() and "__pycache__" not in path.parts)

    def judge_completeness(self):
        """P3：kind / 导出 / 形状三方集合一致；definitions 不再被静默清空。"""
        if not self.registry_ok:
            return
        expected_names = {"atlas.%s.schema.json" % kind for kind in self.kinds}
        for kind in self.kinds:
            file_name = "atlas.%s.schema.json" % kind
            if file_name not in self.exports:
                self.note_drift("schema-export-missing", "atlas schema --all",
                                "kind 在 --list 里、但 --all 没导出 %s；requirements() 会静默跳过"
                                % file_name, field=kind)
        for file_name in sorted(set(self.exports) - expected_names):
            self.note_drift("schema-export-orphan", "atlas schema --all",
                            "导出里多出未在 --list 登记的 %s" % file_name, field=file_name)
        missing_exports = {"atlas.%s.schema.json" % kind for kind in self.kinds} - set(self.exports)
        for kind in self.kinds:
            if "atlas.%s.schema.json" % kind in missing_exports:
                continue  # schema-export-missing 已点名，不重复报形状缺失
            if kind not in self.shapes:
                self.note_drift("contract-shape-missing", (GENERATED / SHAPE_FILE).as_posix(),
                                "注册表有该 kind，但生成形状表里没有", field=kind)
        for kind in sorted(set(self.shapes) - set(self.kinds)):
            self.note_drift("contract-shape-orphan", (GENERATED / SHAPE_FILE).as_posix(),
                            "生成形状表里有注册表没有的 kind", field=kind)
        for kind in self.kinds:
            path = self.exports.get("atlas.%s.schema.json" % kind)
            if path is None:
                continue
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
            except ValueError as exc:
                self.note_drift("schema-export-invalid", "atlas.%s.schema.json" % kind,
                                "导出的 schema 不是合法 JSON：%s" % exc)
                continue
            if "$defs" in document:
                self.note_drift("schema-defs-renamed", "atlas.%s.schema.json" % kind,
                                "注册表用 $defs 而不是 definitions；requirements() 只读 definitions，"
                                "嵌套形状会被静默清空", field="/$defs")
            exported = set(document.get("definitions") or {})
            generated = set((self.shapes.get(kind) or {}).get("definitions") or {})
            if exported != generated:
                self.note_drift("contract-definitions-dropped",
                                (GENERATED / SHAPE_FILE).as_posix(),
                                "导出的 definitions %s 与生成形状的 %s 不一致"
                                % (sorted(exported), sorted(generated)), field=kind)

    def judge_snapshots(self):
        """P4：schemas/ 快照逐文件 == 当前 --all 输出（类型/format/enum/pattern/描述的唯一覆盖）。"""
        schema_dir = self.root / SCHEMAS
        if not schema_dir.is_dir() or not self.exports:
            return
        self.checked["schema_files"] = sum(1 for path in schema_dir.glob("*.json"))
        expected_names = set()
        for kind in self.kinds:
            file_name = "atlas.%s.schema.json" % kind
            expected_names.add(file_name)
            export = self.exports.get(file_name)
            if export is None:
                continue  # judge_completeness 已报 schema-export-missing
            rel = (SCHEMAS / file_name).as_posix()
            snapshot = schema_dir / file_name
            if not snapshot.is_file():
                self.note_drift("schema-missing", rel,
                                "schemas/ 缺当前注册表 kind 的快照；跑 atlas schema --all --out schemas")
                continue
            snapshot_text = snapshot.read_text(encoding="utf-8")
            export_text = export.read_text(encoding="utf-8")
            if snapshot_text == export_text:
                continue
            detail, field = self.snapshot_detail(export_text, snapshot_text)
            self.note_drift("schema-stale", rel, detail, field)
        for path in sorted(schema_dir.glob("*.json")):
            if path.name not in expected_names and path.name != PLAN_SNAPSHOT:
                self.note_drift("schema-orphan", (SCHEMAS / path.name).as_posix(),
                                "既不属于注册表也不在白名单（遗留旧快照应删除）")

    @staticmethod
    def snapshot_detail(export_text, snapshot_text):
        try:
            export_document = json.loads(export_text)
            snapshot_document = json.loads(snapshot_text)
        except ValueError as exc:
            return "快照或导出不是合法 JSON：%s" % exc, None
        diff = json_pointer_diff(export_document, snapshot_document)
        if diff is None:
            return "字节不同但 JSON 语义相同（缩进/键序/行尾）", None
        pointer, expected_value, actual_value = diff
        return ("schema 已变而快照没重导：首个不同字段 %s（注册表 %s，快照 %s）"
                % (pointer, expected_value, actual_value), pointer)

    def judge_freshness(self):
        """P5：二进制新鲜度。默认只告警；--require-fresh 时升级为「无法验证」（2）。"""
        if not self.binary_ok:
            return
        newest_path, newest_mtime = newest_source(self.root)
        binary_mtime = self.binary.get("mtime")
        self.binary["newest_source"] = str(newest_path) if newest_path else None
        self.binary["newest_source_mtime"] = newest_mtime
        fresh = not newest_mtime or not binary_mtime or newest_mtime <= binary_mtime
        self.binary["fresh"] = fresh
        if fresh:
            return
        detail = ("二进制比 %s 旧 %.0f 秒；可能不含最新改动，先 cargo build -p atlas-cli --bins"
                  % (newest_path, newest_mtime - binary_mtime))
        if self.require_fresh:
            self.note_unverifiable("binary-stale", str(self.atlas_bin), detail)
        else:
            self.warnings.append({"class": "binary-stale", "path": str(self.atlas_bin),
                                  "detail": detail})

    # ---------------------------------------------------------------- 收尾

    def run(self):
        self.check_inputs()
        try:
            self.gen = load_generator()
        except (OSError, ImportError) as exc:
            self.note_unverifiable("generator-missing", "scripts/gen_python_contract.py",
                                   "%s: %s" % (type(exc).__name__, exc))
        if self.binary_ok and self.gen is not None:
            try:
                self.collect_registry()
            except SystemExit as exc:
                self.note_unverifiable("generator-input-failed", "scripts/gen_python_contract.py",
                                       str(exc)[:400])
            except Exception as exc:  # 未预期异常也是「无法验证」，不是干净
                self.note_unverifiable("probe-crashed", "collect_registry",
                                       "%s: %s" % (type(exc).__name__, exc))
        for judge in (self.judge_contract, self.judge_extras, self.judge_completeness,
                      self.judge_snapshots, self.judge_freshness):
            try:
                judge()
            except Exception as exc:
                self.note_unverifiable("probe-crashed", judge.__name__,
                                       "%s: %s" % (type(exc).__name__, exc))
        code = UNVERIFIABLE if self.unverifiable else (DRIFT if self.drift else CLEAN)
        return self.report(code)

    def report(self, code):
        payload = {
            "probe": "contract_drift_probe",
            "probe_version": 1,
            "root": str(self.root),
            "atlas_bin": self.binary.get("path"),
            "binary": self.binary,
            "checked": self.checked,
            "drift": self.drift,
            "unverifiable": self.unverifiable,
            "warnings": self.warnings,
            "ok": code == CLEAN,
            "exit": code,
        }
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        self.summarize(code)
        self.cleanup()
        return code

    def summarize(self, code):
        verdict = {CLEAN: "OK", DRIFT: "DRIFT", UNVERIFIABLE: "UNVERIFIABLE"}[code]
        print("contract-drift-probe: %s root=%s kinds=%s generated=%s/%s schemas=%s"
              " drift=%d unverifiable=%d"
              % (verdict, self.root, self.checked.get("kinds", "?"),
                 self.checked.get("generated_files_actual", "?"),
                 self.checked.get("generated_files_expected", "?"),
                 self.checked.get("schema_files", "?"),
                 len(self.drift), len(self.unverifiable)), file=sys.stderr)
        for item in self.drift[:200]:
            suffix = " [field=%s]" % item["field"] if item.get("field") else ""
            print("  [drift:%s] %s :: %s%s"
                  % (item["class"], item["path"], item["detail"], suffix), file=sys.stderr)
        if len(self.drift) > 200:
            print("  ... 其余 %d 条见 stdout JSON" % (len(self.drift) - 200), file=sys.stderr)
        for item in self.unverifiable:
            print("  [unverifiable:%s] %s :: %s"
                  % (item["class"], item["path"], item["detail"]), file=sys.stderr)
        for item in self.warnings:
            print("  [warn:%s] %s :: %s"
                  % (item["class"], item["path"], item["detail"]), file=sys.stderr)
        if code == UNVERIFIABLE:
            print("  [exit] 2 = 无法验证；不要把它当成干净", file=sys.stderr)

    def cleanup(self):
        if self.export_dir:
            shutil.rmtree(self.export_dir, ignore_errors=True)
            self.export_dir = None


def parse_argv(argv):
    options = {"root": None, "atlas_bin": None, "require_fresh": False}
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in ("--require-fresh", "--fresh"):
            options["require_fresh"] = True
            index += 1
        elif token.startswith("--root="):
            options["root"] = token.split("=", 1)[1]
            index += 1
        elif token == "--root":
            index += 1
            if index >= len(argv):
                raise ValueError("--root 后面缺值")
            options["root"] = argv[index]
            index += 1
        elif token.startswith("--atlas-bin="):
            options["atlas_bin"] = token.split("=", 1)[1]
            index += 1
        elif token == "--atlas-bin":
            index += 1
            if index >= len(argv):
                raise ValueError("--atlas-bin 后面缺值")
            options["atlas_bin"] = argv[index]
            index += 1
        else:
            raise ValueError("不认识的参数 %r；支持 --root PATH / --atlas-bin PATH / --require-fresh"
                             % token)
    return options


def main(argv=None):
    tokens = sys.argv[1:] if argv is None else list(argv)
    try:
        options = parse_argv(tokens)
    except ValueError as exc:
        payload = {"probe": "contract_drift_probe", "probe_version": 1,
                   "ok": False, "exit": UNVERIFIABLE, "checked": {},
                   "drift": [], "warnings": [],
                   "unverifiable": [{"class": "bad-arguments", "path": "", "detail": str(exc)}]}
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        print("contract-drift-probe: UNVERIFIABLE（参数错误）：%s" % exc, file=sys.stderr)
        return UNVERIFIABLE
    root = Path(options["root"]).expanduser().resolve() if options["root"] else PROBE_ROOT
    binary = (Path(options["atlas_bin"]).expanduser().resolve()
              if options["atlas_bin"] else default_binary(root))
    return Probe(root, binary, options["require_fresh"]).run()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
