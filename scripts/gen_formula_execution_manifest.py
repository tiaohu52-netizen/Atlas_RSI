"""生成公式执行清单（设计 §5.2）：从 Rust 单一来源派生，不手抄。

派生来源（全部只读）：
- `integration/formula_single_source_manifest.json`：已迁移 crate / 生产源 / formula_ids；
- `integration/formula_declared_not_produced.json`：已登记但生产侧显式声明不作为生产方的公式（`declared_not_formula`）；
- `integration/formula_consumed_by.json`：已登记、由 python-ir 按名消费的公式（IR 文档 op / IR 节点装配 / 直接求值）；
- 生产源里的 `formula_bindings`：量名 → formula_id（调用方口径的绑定事实）；
- crate 的 `SCHEMA_*` 常量：输入/输出 schema 引用（类型单一来源，不手抄 id）；
- `crates/atlas-formula/formulas/` 下的 `.atlas` 源文件：公式行原文 → sha256 摘要 + 所需内核；
- `crates/atlas-assembly/src/adapters/*.rs`：operation 规格与 invoke 臂 → operation_id。

公式库覆盖（`library`）把 `formulas/` 下的每一条登记行都列出来（摘要、签名、内核、来源，
以及迁移台账里登记的生产方 crate）——清单因此覆盖公式库的全部登记行，而不只是已迁移的 operation 条目。
例外台账里的 id 仍登记在库，但生产侧以 `provenance.declared_not_formula` 显式声明不作为生产方，
因此从 `formulas_without_registered_producer` 扣除并单列 `declared_not_produced`：它们是已声明的
例外，不是漏绑。台账记错一条就会把一条真漏绑洗成例外，所以逐条校验「登记在库 / 未进迁移
`formula_ids` / 不在生产源文本」。

`integration/formula_consumed_by.json` 登记「被 python-ir 按名消费、因此不需要 Rust 生产方」的公式：
同样从 `formulas_without_registered_producer` 扣除并单列 `consumed_by`。它与例外台账互斥（同一 id 不得
两边都登记），也不得与迁移台账的 `formula_ids` 重叠——有 Rust 生产方的 id 不再属于这一类。该类只参与
coverage 的分类口径：生产方义务仍由迁移台账与生产源文本判定，纪律规则不读它。

输出 `integration/formula_execution_manifest.json`。任何派生不出来的字段写 null 并
在 `unresolved` 里点名原因，**不猜、不补默认值**。重复运行结果逐字节稳定（键排序）。

生产源是**模块**而不是单个文件：`crates/x/src/foo` 表示模块根 `foo.rs` ＋ 同名
子目录 `foo/**` 的整棵源码树（测试 oracle 不在生产源里）。目录拆分不改变派生口径。

`--check` 口径：只比对不写盘——入库工件必须与生成器输出**逐字节相同**（固定 LF，
不随宿主平台行尾漂移）。例外台账的自校验两种模式都跑：登记在库、未进迁移 `formula_ids`、
不在生产源文本；`consumed_by` 台账的自校验同样两种模式都跑：登记在库、未进迁移
`formula_ids`、不与例外台账重叠、形状合法，任一不成立即失败。
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / "integration" / "formula_single_source_manifest.json"
DECLARED = ROOT / "integration" / "formula_declared_not_produced.json"
CONSUMED_BY = ROOT / "integration" / "formula_consumed_by.json"
FORMULAS = ROOT / "crates" / "atlas-formula" / "formulas"
ADAPTERS = ROOT / "crates" / "atlas-assembly" / "src" / "adapters"
OUT = ROOT / "integration" / "formula_execution_manifest.json"

CONST = re.compile(r'pub const (SCHEMA_[A-Z0-9_]+)\s*:\s*&str\s*=\s*"(atlas\.[a-z0-9_]+/\d+)"')
FORMULA_ROW = re.compile(r"^formula\s+([A-Za-z_][A-Za-z_0-9]*)\s*\(([^)]*)\)\s*->\s*([^=]+)=(.*)$",
                         re.M | re.S)
KERNEL_CALL = re.compile(r"\b([a-z_][a-z_0-9]*)\s*\(")
BINDINGS = re.compile(r'"formula_bindings"\s*(?::|\]\s*=)\s*', re.M)


def formula_rows() -> dict:
    """formula_id → {source_digest, kernels, signature, source}（source_digest 取登记行原文）。"""
    rows = {}
    for path in sorted(FORMULAS.rglob("*.atlas")):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"^formula\s+([A-Za-z_][A-Za-z_0-9]*)[^\n]*", text, re.M):
            name = match.group(1)
            start = match.start()
            nxt = re.search(r"^formula\s+", text[match.end():], re.M)
            end = match.end() + (nxt.start() if nxt else len(text) - match.end())
            body = text[start:end].strip()
            kernels = sorted({k for k in KERNEL_CALL.findall(body.split("=", 1)[-1])
                              if k not in {"formula", name}})
            rows[name] = {
                "source_digest": "sha256:" + hashlib.sha256(body.encode("utf-8")).hexdigest(),
                "kernels": kernels,
                "signature": body.split("=", 1)[0].strip(),
                "source": str(path.relative_to(ROOT)).replace("\\", "/"),
            }
    return rows


def crate_schemas(crate: str) -> dict:
    src = ROOT / "crates" / crate / "src"
    out = {}
    for path in sorted(src.rglob("*.rs")):
        if "tests" in path.parts:
            continue
        for match in CONST.finditer(path.read_text(encoding="utf-8")):
            out[match.group(1)] = match.group(2)
    return out


def module_files(declared: str) -> List[Path]:
    """生产源模块 → 整棵源码树（模块根文件 + 同名子目录）。

    声明的是模块不是单个文件：目录拆分把代码搬进 `foo/` 后仍是同一个生产源，
    派生口径不随搬家改变。测试 oracle（模块树内的 `tests.rs` / `tests/` 目录）
    不在生产源里——排除按模块树内相对位置判定。
    """
    module = ROOT / (declared[:-3] if declared.endswith(".rs") else declared)
    candidates: List[Any] = []
    root_file = module.parent / (module.name + ".rs")
    if root_file.is_file():
        candidates.append((root_file, ""))
    if module.is_dir():
        for path in sorted(module.rglob("*.rs")):
            if path.is_file():
                candidates.append((path, path.relative_to(module).as_posix()))
    files = []
    for path, tail in candidates:
        parts = tail.split("/")
        if parts[-1] == "tests.rs" or any(part == "tests" for part in parts[:-1]):
            continue
        files.append(path)
    return sorted(set(files))


def module_text(declared: str) -> str:
    """模块整棵源码树拼成的文本——一个模块就是一个生产源。"""
    return "\n".join(path.read_text(encoding="utf-8") for path in module_files(declared))


def load_declared() -> tuple:
    """读例外台账；缺文件或没有条目直接失败（不按「零例外」继续）。

    `formulas_without_registered_producer` 的口径依赖这份清单：缺文件时若静默按零例外
    处理，台账被删也不报红，已声明的例外会重新混进漏绑计数。扣除口径必须显式存在。
    """
    if not DECLARED.is_file():
        return None, ["例外台账不存在: integration/formula_declared_not_produced.json"]
    payload = json.loads(DECLARED.read_text(encoding="utf-8"))
    subkinds = payload.get("subkinds")
    if not isinstance(subkinds, dict) or not subkinds:
        return None, ["例外台账缺 subkinds 词表（B/C 语义靠它定）"]
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        return None, ["例外台账没有 entries（没有任何例外登记）"]
    return {"subkinds": subkinds, "entries": entries}, []


def declared_problems(ledger: dict, rows: dict, migration: Sequence[Any], texts: dict) -> list:
    """例外台账逐条自校验：登记在库、未进迁移 formula_ids、不在生产源文本。

    第三条是关闭洗绿通道的判据：纪律 `formula_execution_has_single_source` 只判
    `formula_id in 生产源文本`，所以一个 id 只要还留在任何生产源文本里，就能被塞进
    已登记行的 `formula_ids` 而不撞子串检查。声明的例外必须两头都不在。

    第四道是声明本身可核对：`provenance_key` 必须出现在 `declared_not_formula` 块里，
    台账不能替生产侧凭空声明。
    """
    fields = ("formula_id", "crate", "source", "provenance_key", "subkind", "reason")
    registered = set()
    for item in migration:
        registered.update(item["formula_ids"])
    problems = []
    seen = set()
    for entry in ledger["entries"]:
        if not isinstance(entry, dict):
            problems.append("条目不是对象: %r" % (entry,))
            continue
        absent = [field for field in fields if not entry.get(field)]
        if absent:
            problems.append("%s: 缺字段 %s"
                            % (entry.get("formula_id") or "<无 formula_id>", ", ".join(absent)))
            continue
        formula_id = entry["formula_id"]
        if formula_id in seen:
            problems.append("%s: 重复登记" % formula_id)
        seen.add(formula_id)
        if entry["subkind"] not in ledger["subkinds"]:
            problems.append("%s: subkind %r 不在台账词表里" % (formula_id, entry["subkind"]))
        if formula_id not in rows:
            problems.append("%s: 公式库里没有这条登记行（台账不能指向不存在的公式）" % formula_id)
        if formula_id in registered:
            problems.append("%s: 已在迁移台账的 formula_ids 里（既是生产方就不能算例外）" % formula_id)
        if not (ROOT / "crates" / entry["crate"]).is_dir():
            problems.append("%s: crate %r 不存在" % (formula_id, entry["crate"]))
        prefix = "crates/%s/src/" % entry["crate"]
        if not str(entry["source"]).startswith(prefix):
            problems.append("%s: source %r 不在 %r 下" % (formula_id, entry["source"], prefix))
        files = module_files(entry["source"])
        if not files:
            problems.append("%s: source %r 没有生产源码文件" % (formula_id, entry["source"]))
            continue
        if entry["source"] not in texts:
            texts[entry["source"]] = module_text(entry["source"])
        own = texts[entry["source"]]
        after = own.split("declared_not_formula", 1)
        if len(after) == 1:
            problems.append("%s: source %r 没有 declared_not_formula 声明"
                            % (formula_id, entry["source"]))
        elif ('"%s"' % entry["provenance_key"]) not in after[1]:
            problems.append("%s: provenance_key %r 不在 declared_not_formula 里（声明不可核对）"
                            % (formula_id, entry["provenance_key"]))
        hit = sorted(source for source, text in texts.items() if formula_id in text)
        if hit:
            problems.append("%s: 名字仍出现在生产源文本里（洗绿通道未关闭）: %s"
                            % (formula_id, ", ".join(hit)))
    return problems


def load_consumed_by() -> tuple:
    """读 python-ir 消费台账；缺文件或没有条目直接失败（不按「零消费」继续）。

    `formulas_without_registered_producer` 的口径依赖这份台账：缺文件时若静默按零消费
    处理，台账被删也不报红，已声明的消费会重新混进漏绑计数。扣除口径必须显式存在。
    """
    if not CONSUMED_BY.is_file():
        return None, ["消费台账不存在: integration/formula_consumed_by.json"]
    payload = json.loads(CONSUMED_BY.read_text(encoding="utf-8"))
    subkinds = payload.get("subkinds")
    if not isinstance(subkinds, dict) or not subkinds:
        return None, ["消费台账缺 subkinds 词表（D/E/F 语义靠它定）"]
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        return None, ["消费台账没有 entries（没有任何 python-ir 消费登记）"]
    return {"subkinds": subkinds, "entries": entries}, []


def consumed_by_problems(ledger: dict, rows: dict, migration: Sequence[Any],
                         declared_ids: set) -> list:
    """消费台账逐条自校验：登记在库、未进迁移 formula_ids、不与例外台账重叠、形状合法。

    第二条关闭洗绿通道：id 已在迁移台账的 formula_ids 里（有 Rust 生产方）就不能再声明成
    「被 python-ir 消费」，否则生产方义务会被一条声明绕过。第三条要求两个声明类互斥：同一
    id 只能在「有生产方 / 被 python-ir 消费 / 生产侧显式不生产」三者里占一个。

    第四条把声明钉在可核对形状上：consumer 必须是仓内存在的 .py 或 .json，站点必须指向该
    consumer（.py 带行号），subkind 必须在台账词表里。
    """
    fields = ("formula_id", "consumer", "consumer_site", "provenance_key", "subkind", "reason")
    registered = set()
    for item in migration:
        registered.update(item["formula_ids"])
    problems = []
    seen = set()
    for entry in ledger["entries"]:
        if not isinstance(entry, dict):
            problems.append("条目不是对象: %r" % (entry,))
            continue
        absent = [field for field in fields if not entry.get(field)]
        if absent:
            problems.append("%s: 缺字段 %s"
                            % (entry.get("formula_id") or "<无 formula_id>", ", ".join(absent)))
            continue
        formula_id = entry["formula_id"]
        if formula_id in seen:
            problems.append("%s: 重复登记" % formula_id)
        seen.add(formula_id)
        if entry["subkind"] not in ledger["subkinds"]:
            problems.append("%s: subkind %r 不在台账词表里" % (formula_id, entry["subkind"]))
        if formula_id not in rows:
            problems.append("%s: 公式库里没有这条登记行（台账不能指向不存在的公式）" % formula_id)
        if formula_id in registered:
            problems.append("%s: 已在迁移台账的 formula_ids 里（有生产方就不能算 python-ir 消费）"
                            % formula_id)
        if formula_id in declared_ids:
            problems.append("%s: 已在 declared_not_produced 里（两个声明类互斥）" % formula_id)
        consumer = entry["consumer"]
        path = ROOT / consumer
        if not path.is_file():
            problems.append("%s: consumer %r 不存在" % (formula_id, consumer))
            continue
        if path.suffix not in {".py", ".json"}:
            problems.append("%s: consumer %r 不是 .py/.json" % (formula_id, consumer))
        site = str(entry["consumer_site"])
        tail = site.rsplit(":", 1)
        if len(tail) == 2 and tail[0] == consumer and tail[1].isdigit():
            pass
        elif path.suffix == ".json" and site == consumer:
            pass
        else:
            problems.append("%s: consumer_site %r 不指向 consumer %r（.py 必须带行号）"
                            % (formula_id, site, consumer))
    return problems


def _top_level_fields(block: str):
    """Yield key/value text from a Rust struct-like macro object."""
    fields = []
    depth = 0
    in_string = False
    escaped = False
    start = 1
    for index in range(1, len(block) - 1):
        char = block[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[(":
            depth += 1
        elif char in "}])":
            depth -= 1
        elif char == "," and depth == 0:
            fields.append(block[start:index].strip())
            start = index + 1
    if block[start:-1].strip():
        fields.append(block[start:-1].strip())
    for field in fields:
        match = re.match(r'"([A-Za-z_0-9]+)"\s*:\s*(.*)$', field, re.S)
        if match:
            yield match.group(1), match.group(2).strip()


def _formula_values(expression: str, aliases: dict, match_bindings: dict) -> list:
    literal = re.fullmatch(r'"([A-Za-z_][A-Za-z_0-9]*)"', expression.strip())
    if literal:
        return [literal.group(1)]
    names = set(re.findall(r"\b[A-Za-z_][A-Za-z_0-9]*\b", expression))
    values = set(re.findall(r'"([A-Za-z_][A-Za-z_0-9]*)"', expression))
    for name in names:
        values.update(aliases.get(name, ()))
        values.update(match_bindings.get(name, ()))
    return sorted(values)


def _match_bindings(text: str) -> dict:
    out = {}
    pattern = re.compile(r"let\s*\(([^)]*)\)\s*=\s*match\b")
    for match in pattern.finditer(text):
        targets = [name.strip() for name in match.group(1).split(",")]
        opening = text.find("{", match.end())
        if opening < 0:
            continue
        depth = 0
        in_string = False
        escaped = False
        closing = None
        for index in range(opening, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    closing = index
                    break
        if closing is None:
            continue

        body = text[opening + 1:closing]
        arms = []
        cursor = 0
        depth = 0
        in_string = False
        escaped = False
        while cursor < len(body) - 1:
            char = body[cursor]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char in "{[(":
                depth += 1
            elif char in "}])":
                depth -= 1
            elif body[cursor:cursor + 2] == "=>" and depth == 0:
                start = cursor + 2
                next_arm = re.search(r"(?:^|,)\s*[^,{}]+?\s*=>", body[start:], re.S)
                end = start + next_arm.start() if next_arm else len(body)
                arm_body = body[start:end]
                tuples = re.findall(r"\(([^()]*)\)", arm_body)
                returned = next((value for value in reversed(tuples)
                                 if re.search(r'"[A-Za-z_][A-Za-z_0-9]*"', value)), None)
                if returned is not None:
                    arms.append([part.strip() for part in returned.split(",")])
                cursor = end
                depth = 0
                in_string = False
                escaped = False
                continue
            cursor += 1

        for index, target in enumerate(targets):
            values = set()
            for arm in arms:
                if index < len(arm):
                    values.update(re.findall(r'"([A-Za-z_][A-Za-z_0-9]*)"', arm[index]))
            if values:
                out[target] = sorted(values)
    return out


def bindings_of(text: str, registered: set) -> dict:
    """生产源里 formula_bindings 的量名→公式 ID，覆盖字面量、别名、分支与 Map。"""
    aliases = {}
    for match in re.finditer(r"\b(?:let|const)\s+([A-Za-z_][A-Za-z_0-9]*)\s*=\s*([^;]+);", text, re.S):
        values = re.findall(r'"([A-Za-z_][A-Za-z_0-9]*)"', match.group(2))
        if values:
            aliases[match.group(1)] = sorted(set(values))
    match_bindings = _match_bindings(text)
    maps = {}
    for match in re.finditer(
            r"let\s+mut\s+([A-Za-z_][A-Za-z_0-9]*)\s*=\s*json!\(\s*(\{.*?\})\s*\)",
            text, re.S):
        maps[match.group(1)] = {
            key: _formula_values(expression, aliases, match_bindings)
            for key, expression in _top_level_fields(match.group(2))
        }
    out = {}

    def add(key: str, values: list) -> None:
        registered_values = set(values) & registered
        if registered_values:
            out.setdefault(key, set()).update(registered_values)

    for match in BINDINGS.finditer(text):
        remainder = text[match.end():]
        if remainder.startswith("{"):
            depth = 0
            in_string = False
            escaped = False
            for index, char in enumerate(remainder):
                if in_string:
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == '"':
                        in_string = False
                elif char == '"':
                    in_string = True
                elif char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        block = remainder[:index + 1]
                        for key, expression in _top_level_fields(block):
                            add(key, _formula_values(expression, aliases, match_bindings))
                        break
        else:
            wrapped = re.match(
                r"Value::Object\(\s*([A-Za-z_][A-Za-z_0-9]*)(?:\.clone\(\))?\s*\)", remainder)
            identifier = re.match(r"([A-Za-z_][A-Za-z_0-9]*)", remainder)
            if wrapped:
                identifier = wrapped
            if identifier:
                alias = identifier.group(1)
                for key, value in re.findall(
                        r'%s\.insert\(\s*"([A-Za-z_][A-Za-z_0-9.]*)"(?:\.into\(\))?\s*,\s*json!\("([A-Za-z_][A-Za-z_0-9]*)"\)\s*\)' % re.escape(alias),
                        text):
                    add(key, [value])
                for key, value in re.findall(
                        r'%s\["([A-Za-z_][A-Za-z_0-9.]*)"\]\s*=\s*json!\("([A-Za-z_][A-Za-z_0-9]*)"\)' % re.escape(alias),
                        text):
                    add(key, [value])
                for key, values in maps.get(alias, {}).items():
                    add(key, values)
    return {key: (items[0] if len(items := sorted(values)) == 1 else items)
            for key, values in sorted(out.items())}


ARM = re.compile(r'"([a-z_0-9]+\.[a-z_0-9]+)"\s*=>')
ARM_STOP = re.compile(r"^(?:impl |fn |pub fn |pub\(crate\) fn )", re.M)


def operation_index() -> dict:
    """crate 的 evaluate_* 函数名 → operation_id（从 invoke 臂反查，不猜）。

    臂有两种收口形态：`"op" => (|| { … })(),` 与 `"op" => { … }`。按**下一条臂头**
    切片（再按顶层 item 起始兜底），两种形态都能圈住自己的臂体，不会把邻臂的调用
    算到本臂头上。
    """
    index = {}
    for path in sorted(ADAPTERS.rglob("*.rs")):
        if "tests" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        marks = list(ARM.finditer(text))
        for position, mark in enumerate(marks):
            end = marks[position + 1].start() if position + 1 < len(marks) else len(text)
            body = text[mark.end():end]
            stop = ARM_STOP.search(body)
            if stop:
                body = body[:stop.start()]
            op = mark.group(1)
            for call in re.findall(r"\b(evaluate_[a-z_0-9]+)\s*\(", body):
                index.setdefault(call, op)
            for comp, fn in re.findall(r"atlas_([a-z_0-9]+)::([a-z_0-9]+)\s*\(", body):
                index.setdefault("atlas_%s::%s" % (comp, fn), op)
    return index


def evaluate_fns(crate: str, text: str) -> list:
    return sorted(set(re.findall(r"pub fn (evaluate_[a-z_0-9]+)\s*\(", text)))


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    check_only = "--check" in argv
    migration = json.loads(MIGRATION.read_text(encoding="utf-8"))
    rows = formula_rows()
    ops = operation_index()
    entries = []
    texts = {}
    for item in migration:
        crate = item["crate"]
        source = item["source"]
        text = module_text(source)
        texts[source] = text
        schemas = crate_schemas(crate)
        request = sorted(v for k, v in schemas.items() if k.endswith("_REQUEST"))
        product = sorted(v for k, v in schemas.items() if not k.endswith("_REQUEST"))
        bindings = bindings_of(text, set(rows))
        unresolved = []
        operation_ids = sorted({ops[fn] for fn in evaluate_fns(crate, text) if fn in ops})
        if not operation_ids:
            unresolved.append("operation_id: invoke 臂里没找到本 crate 的 evaluate_* 调用")
        formulas = []
        for fid in item["formula_ids"]:
            row = rows.get(fid)
            if row is None:
                unresolved.append("formula_id %s: 公式库里没有登记行" % fid)
                continue
            formulas.append(dict(formula_id=fid, **row))
        bound = sorted({
            formula_id
            for value in bindings.values()
            for formula_id in (value if isinstance(value, list) else [value])
        })
        for fid in bound:
            if fid not in item["formula_ids"]:
                unresolved.append("formula_bindings 里的 %s 不在迁移清单 formula_ids 里" % fid)
        entries.append({
            "crate": crate,
            "operation_ids": operation_ids,
            "source": source,
            "binding_marker": item.get("binding_marker", "library().eval"),
            "request_schemas": request,
            "product_schemas": product,
            "port_bindings": bindings,
            "formulas": formulas,
            "status_policy": "由事实计算：crate 自己的域校验产 missing/undetermined/needs_backend，"
                             "公式失败不回退手写算式；调用方结论不被采信",
            "unresolved": unresolved,
        })
    ledger, ledger_issues = load_declared()
    if ledger is None:
        print("declared_not_produced: %s" % "; ".join(ledger_issues))
        return 1
    declared_issues = declared_problems(ledger, rows, migration, texts)
    if declared_issues:
        for note in declared_issues:
            print("  declared_not_produced invalid: %s" % note)
        return 1
    declared_ids = {entry["formula_id"] for entry in ledger["entries"]}
    by_subkind = {name: sum(1 for entry in ledger["entries"] if entry["subkind"] == name)
                  for name in sorted(ledger["subkinds"])}
    consumed, consumed_issues = load_consumed_by()
    if consumed is None:
        print("consumed_by: %s" % "; ".join(consumed_issues))
        return 1
    consumed_by_issues = consumed_by_problems(consumed, rows, migration, declared_ids)
    if consumed_by_issues:
        for note in consumed_by_issues:
            print("  consumed_by invalid: %s" % note)
        return 1
    consumed_ids = {entry["formula_id"] for entry in consumed["entries"]}
    consumed_by_subkind = {name: sum(1 for entry in consumed["entries"] if entry["subkind"] == name)
                           for name in sorted(consumed["subkinds"])}
    registered_producers = {}
    for item in migration:
        for formula_id in item["formula_ids"]:
            registered_producers.setdefault(formula_id, set()).add(item["crate"])
    library = {
        "source": "crates/atlas-formula/formulas/*.atlas",
        "formulas": [
            dict(formula_id=formula_id,
                 registered_producer_crates=sorted(registered_producers.get(formula_id, ())),
                 **rows[formula_id])
            for formula_id in sorted(rows)
        ],
    }
    coverage = {
        "formula_library": len(rows),
        "formulas_with_registered_producer": len(registered_producers),
        "formulas_consumed_by": len(consumed_ids),
        "formulas_without_registered_producer": len(set(rows) - set(registered_producers)
                                                     - declared_ids - consumed_ids),
        "formulas_declared_not_produced": len(declared_ids),
        "migration_entries": len(entries),
        "migration_formula_rows": sum(len(entry["formulas"]) for entry in entries),
    }
    payload = {
        "manifest": "formula_execution",
        "version": 1,
        "generator": "scripts/gen_formula_execution_manifest.py",
        "derived_from": [
            "integration/formula_single_source_manifest.json",
            "integration/formula_declared_not_produced.json（例外台账：显式不生产的公式）",
            "integration/formula_consumed_by.json（python-ir 消费声明：按名消费，不登记 Rust 生产方）",
            "crates/*/src/**（SCHEMA_* 常量与 formula_bindings）",
            "crates/atlas-formula/formulas/*.atlas（登记行原文摘要与内核）",
            "crates/atlas-assembly/src/adapters/*.rs（operation 规格与 invoke 臂）",
        ],
        "entries": entries,
        "library": library,
        "declared_not_produced": {
            "source": "integration/formula_declared_not_produced.json",
            "subkinds": ledger["subkinds"],
            "counts_by_subkind": by_subkind,
            "formulas": [dict(entry) for entry in
                         sorted(ledger["entries"], key=lambda item: item["formula_id"])],
        },
        "consumed_by": {
            "source": "integration/formula_consumed_by.json",
            "subkinds": consumed["subkinds"],
            "counts_by_subkind": consumed_by_subkind,
            "formulas": [dict(entry) for entry in
                         sorted(consumed["entries"], key=lambda item: item["formula_id"])],
        },
        "coverage": coverage,
    }
    # 逐字节写盘（固定 LF）：入库工件与生成器输出同字节，不随宿主平台行尾漂移。
    raw = (json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8")
    total_unresolved = sum(len(e["unresolved"]) for e in entries)
    unbound = [e["crate"] for e in entries if not e["port_bindings"]]
    if check_only:
        current = OUT.read_bytes() if OUT.is_file() else b""
        same = current == raw
        print("check: entries: %d, formulas: %d, unresolved: %d, unbound: %d"
              % (len(entries), sum(len(e["formulas"]) for e in entries), total_unresolved,
                 len(unbound)))
        print("  artifact: %s (tree %d bytes, generated %d bytes)"
              % ("byte-identical" if same else "MISMATCH", len(current), len(raw)))
        print("  library: %d formulas (registered producer: %d, without: %d, declared: %d)"
              % (coverage["formula_library"], coverage["formulas_with_registered_producer"],
                 coverage["formulas_without_registered_producer"],
                 coverage["formulas_declared_not_produced"]))
        print("  declared: %d exceptions (integration/formula_declared_not_produced.json)"
              % coverage["formulas_declared_not_produced"])
        print("  consumed_by: %d declarations (integration/formula_consumed_by.json)"
              % len(consumed_ids))
        for entry in entries:
            for note in entry["unresolved"]:
                print("  unresolved %s: %s" % (entry["crate"], note))
        for crate in unbound:
            print("  unbound %s: 公式没有被任何量引用（缺端口绑定）" % crate)
        return 0 if (same and not total_unresolved and not unbound) else 1
    OUT.write_bytes(raw)
    print("entries: %d, formulas: %d, unresolved: %d, unbound: %d"
          % (len(entries), sum(len(e["formulas"]) for e in entries), total_unresolved,
             len(unbound)))
    print("  declared: %d exceptions (integration/formula_declared_not_produced.json)"
          % coverage["formulas_declared_not_produced"])
    print("  consumed_by: %d declarations (integration/formula_consumed_by.json)"
          % len(consumed_ids))
    for entry in entries:
        for note in entry["unresolved"]:
            print("  unresolved %s: %s" % (entry["crate"], note))
    for crate in unbound:
        print("  unbound %s: 公式没有被任何量引用（缺端口绑定）" % crate)
    # 验收门按退出码判定：有未决项或空绑定即失败，不能靠打印后照常退出。
    return 1 if total_unresolved or unbound else 0


if __name__ == "__main__":
    raise SystemExit(main())
