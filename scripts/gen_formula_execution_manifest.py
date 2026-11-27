"""生成公式执行清单（设计 §5.2）：从 Rust 单一来源派生，不手抄。

派生来源（全部只读）：
- `integration/formula_single_source_manifest.json`：已迁移 crate / 生产源 / formula_ids；
- 生产源里的 `formula_bindings`：量名 → formula_id（调用方口径的绑定事实）；
- crate 的 `SCHEMA_*` 常量：输入/输出 schema 引用（类型单一来源，不手抄 id）；
- `crates/atlas-formula/formulas/` 下的 `.atlas` 源文件：公式行原文 → sha256 摘要 + 所需内核；
- `crates/atlas-assembly/src/adapters/*.rs`：operation 规格与 invoke 臂 → operation_id。

输出 `integration/formula_execution_manifest.json`。任何派生不出来的字段写 null 并
在 `unresolved` 里点名原因，**不猜、不补默认值**。重复运行结果逐字节稳定（键排序）。
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / "integration" / "formula_single_source_manifest.json"
FORMULAS = ROOT / "crates" / "atlas-formula" / "formulas"
ADAPTERS = ROOT / "crates" / "atlas-assembly" / "src" / "adapters"
OUT = ROOT / "integration" / "formula_execution_manifest.json"

CONST = re.compile(r'pub const (SCHEMA_[A-Z0-9_]+)\s*:\s*&str\s*=\s*"(atlas\.[a-z0-9_]+/\d+)"')
FORMULA_ROW = re.compile(r"^formula\s+([A-Za-z_][A-Za-z_0-9]*)\s*\(([^)]*)\)\s*->\s*([^=]+)=(.*)$",
                         re.M | re.S)
KERNEL_CALL = re.compile(r"\b([a-z_][a-z_0-9]*)\s*\(")
BINDINGS = re.compile(r'"formula_bindings"\s*(?::|\]\s*=)\s*', re.M)


def formula_rows() -> dict:
    """formula_id → {digest, kernels, signature, source}（摘要取登记行原文）。"""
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
                "digest": "sha256:" + hashlib.sha256(body.encode("utf-8")).hexdigest(),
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


def main() -> int:
    migration = json.loads(MIGRATION.read_text(encoding="utf-8"))
    rows = formula_rows()
    ops = operation_index()
    entries = []
    for item in migration:
        crate = item["crate"]
        source = item["source"]
        text = (ROOT / source).read_text(encoding="utf-8")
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
    payload = {
        "manifest": "formula_execution",
        "version": 1,
        "generator": "scripts/gen_formula_execution_manifest.py",
        "derived_from": [
            "integration/formula_single_source_manifest.json",
            "crates/*/src/**（SCHEMA_* 常量与 formula_bindings）",
            "crates/atlas-formula/formulas/*.atlas（登记行原文摘要与内核）",
            "crates/atlas-assembly/src/adapters/*.rs（operation 规格与 invoke 臂）",
        ],
        "entries": entries,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                   encoding="utf-8")
    total_unresolved = sum(len(e["unresolved"]) for e in entries)
    unbound = [e["crate"] for e in entries if not e["port_bindings"]]
    print("entries: %d, formulas: %d, unresolved: %d, unbound: %d"
          % (len(entries), sum(len(e["formulas"]) for e in entries), total_unresolved,
             len(unbound)))
    for entry in entries:
        for note in entry["unresolved"]:
            print("  unresolved %s: %s" % (entry["crate"], note))
    for crate in unbound:
        print("  unbound %s: 公式没有被任何量引用（缺端口绑定）" % crate)
    # 验收门按退出码判定：有未决项或空绑定即失败，不能靠打印后照常退出。
    return 1 if total_unresolved or unbound else 0


if __name__ == "__main__":
    raise SystemExit(main())
