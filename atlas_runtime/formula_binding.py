"""公式 id 的**绑定位置**解析（formula_execution_has_single_source 的判定内核）。

纪律要判的是「这个 operation 真的经求值器取值」，不是「这个字符串在模块里出现过」。
把 formula_id 写进注释、note 字符串或映射键都曾能让规则机械变绿。本模块只认
**绑定位置**：

1. 求值调用实参：eval_scalar / eval_finite_scalar / eval_vector / eval_value 的
   第一个实参，以及 library().eval(name, …) 的第一个实参；
2. 包装函数实参：模块内本地函数把某个形参原样传给上述求值调用（多级包装也成立，
   例如 scalars → scalar → eval_scalar），则该下标位置的实参是绑定位置；
3. 常量溯源：const / static / let NAME: &str = "id"; 本身不是绑定；只有该常量被
   传给上述绑定位置时，id 才算绑定；
4. formula_bindings 的**值**："formula_bindings": {"读数名": "id"}、
   formula_bindings.insert("读数名", json!("id"))、
   x["formula_bindings"]["读数名"] = json!("id")。键是读数名，不是公式 id。

注释按 Rust 词法先剥掉（字符串与偏移量保持原样），所以注释里的 id 永远不算绑定。
本地同名函数会遮蔽求值器名：模块自己定义了 fn eval_scalar 时，未限定的
eval_scalar(...) 不算求值调用，除非该本地函数确实把形参转发给真正的求值器。

扫描范围由调用方给定：纪律仍只传台账声明的生产源模块树，不扩大到全仓。
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

EVAL_ROOTS = frozenset({"eval_scalar", "eval_finite_scalar", "eval_vector", "eval_value"})
LIBRARY_EVAL = "library().eval"

_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
_RAW = re.compile(r'(?:b|c)?r(#*)"')
_FUNCTION = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z_0-9]*)\s*(?:<[^>]*>)?\s*\(")
_CALL = re.compile(r"([A-Za-z_][A-Za-z_0-9]*(?:(?:::|\.)[A-Za-z_][A-Za-z_0-9]*)*)\s*\(")
_LIBRARY_EVAL_CALL = re.compile(r"\.\s*eval\s*\(")
_LIBRARY_EVAL_ALIAS = re.compile(
    r"\blet\s+(?:mut\s+)?([A-Za-z_][A-Za-z_0-9]*)\s*=\s*library\s*\(\s*\)\s*\.\s*eval\s*;")
_CONSTANT = re.compile(
    r"\b(?:const|static|let)\s+(?:mut\s+)?([A-Za-z_][A-Za-z_0-9]*)\s*"
    r"(?::\s*&(?:'static\s+)?str)?\s*=\s*\"((?:[^\"\\]|\\.)*)\"\s*;")
_BINDINGS_KEY = re.compile(r'"formula_bindings"\s*:?\s*')
_BINDINGS_FIELD = re.compile(r'\s*"([^"]*)"\s*:\s*"((?:[^"\\]|\\.)*)"\s*$')
_BINDINGS_INSERT = re.compile(
    r"([A-Za-z_][A-Za-z_0-9]*)\s*\.\s*insert\s*\(\s*\"(?:[^\"\\]|\\.)*\"(?:\.into\(\))?\s*,\s*"
    r"(?:json!\s*\(\s*)?(\"(?:[^\"\\]|\\.)*\")")
_BINDINGS_INDEX = re.compile(
    r"([A-Za-z_][A-Za-z_0-9]*)\s*\[\s*\"(?:[^\"\\]|\\.)*\"\s*\]\s*=\s*"
    r"(?:json!\s*\(\s*)?(\"(?:[^\"\\]|\\.)*\")")
_BINDINGS_NESTED = re.compile(
    r"\[\s*\"formula_bindings\"\s*\]\s*\[\s*\"(?:[^\"\\]|\\.)*\"\s*\]\s*=\s*"
    r"(?:json!\s*\(\s*)?(\"(?:[^\"\\]|\\.)*\")")


def _literal_end(code: str, index: int) -> int:
    """字符串/原始字符串的结束位置；不在字面量上就原样返回。"""
    if code[index] == '"':
        match = _STRING.match(code, index)
        return match.end() if match else index + 1
    if code[index] in "rbc":
        raw = _RAW.match(code, index)
        if raw and (index == 0 or not (code[index - 1].isalnum() or code[index - 1] == "_")):
            close = '"' + raw.group(1)
            end = code.find(close, raw.end())
            return end + len(close) if end != -1 else len(code)
    return index


def _code(text: str) -> str:
    """把 Rust 注释替换成空格：注释里的 formula_id 不参与绑定判定。

    字符串字面量保持原样（绑定位置要读它们的值）；字符偏移与换行不变，
    所以按行还原位置仍然准确。原始字符串、字符字面量与嵌套块注释都按词法处理。
    """
    blank = list(text)
    index = 0
    size = len(text)
    while index < size:
        end = _literal_end(text, index)
        if end != index:
            index = end
            continue
        if index + 1 < size and text[index] == "/" and text[index + 1] == "/":
            while index < size and text[index] != "\n":
                blank[index] = " "
                index += 1
            continue
        if index + 1 < size and text[index] == "/" and text[index + 1] == "*":
            depth = 0
            while index < size:
                if text.startswith("/*", index):
                    depth += 1
                    index += 2
                    continue
                if text.startswith("*/", index):
                    depth -= 1
                    index += 2
                    if depth == 0:
                        break
                    continue
                if text[index] != "\n":
                    blank[index] = " "
                index += 1
            continue
        if text[index] == "'":
            if index + 1 < size and text[index + 1] == "\\":
                close = index + 2
                while close < size and text[close] != "'":
                    close += 1
                index = close + 1
                continue
            if index + 2 < size and text[index + 2] == "'":
                index += 3
                continue
        index += 1
    return _blank_test_items("".join(blank))


_TEST_ATTRIBUTE = re.compile(r"#\[cfg\(test\)\]")


def _item_end(code: str, start: int) -> int:
    """从属性末尾起，找这一项的结束位置（分号或顶层花括号的闭括号）。"""
    depth = 0
    index = start
    while index < len(code):
        end = _literal_end(code, index)
        if end != index:
            index = end
            continue
        char = code[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == ";" and depth == 0:
            return index
        elif char == "{" and depth == 0:
            return _brace_end(code, index)
        index += 1
    return len(code) - 1


def _blank_test_items(code: str) -> str:
    """内联 cfg(test) 项不算生产绑定：差分算式只许存在于测试 oracle。"""
    blank = list(code)
    for match in _TEST_ATTRIBUTE.finditer(code):
        end = _item_end(code, match.end())
        for index in range(match.start(), end + 1):
            if blank[index] != "\n":
                blank[index] = " "
    return "".join(blank)


def _brace_end(code: str, open_at: int) -> int:
    depth = 0
    index = open_at
    while index < len(code):
        end = _literal_end(code, index)
        if end != index:
            index = end
            continue
        char = code[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return len(code) - 1


def _split_top(text: str, separator: str) -> List[str]:
    parts: List[str] = []
    current: List[str] = []
    depth = 0
    previous = ""
    for char in text:
        if char in "([{<":
            depth += 1
        elif char in ")]}>":
            if not (char == ">" and previous == "-"):
                depth -= 1
        if char == separator and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
        previous = char
    parts.append("".join(current))
    return parts


def _closing_paren(code: str, open_at: int) -> Optional[int]:
    depth = 0
    index = open_at
    while index < len(code):
        end = _literal_end(code, index)
        if end != index:
            index = end
            continue
        if code[index] == "(":
            depth += 1
        elif code[index] == ")":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return None


def _body_start(code: str, close_at: int) -> Optional[int]:
    depth = 0
    index = close_at + 1
    while index < len(code):
        end = _literal_end(code, index)
        if end != index:
            index = end
            continue
        char = code[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "{" and depth == 0:
            return index
        elif char == ";" and depth == 0:
            return None
        index += 1
    return None


def _functions(code: str) -> List[Dict[str, Any]]:
    """本地函数：名字、形参名、函数体区间。形参下标与调用实参下标一一对应。"""
    found: List[Dict[str, Any]] = []
    for match in _FUNCTION.finditer(code):
        open_at = match.end() - 1
        close_at = _closing_paren(code, open_at)
        if close_at is None:
            continue
        params: List[str] = []
        for part in _split_top(code[open_at + 1:close_at], ","):
            param = re.match(r"\s*(?:mut\s+)?([A-Za-z_][A-Za-z_0-9]*)", part)
            if param and param.group(1) != "self":
                params.append(param.group(1))
        body_at = _body_start(code, close_at)
        if body_at is None:
            continue
        found.append({"name": match.group(1), "params": params,
                      "start": body_at, "end": _brace_end(code, body_at)})
    return found


def _argument_spans(code: str, open_at: int) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    depth = 0
    start = open_at + 1
    index = start
    while index < len(code):
        end = _literal_end(code, index)
        if end != index:
            index = end
            continue
        char = code[index]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            if char == ")" and depth == 0:
                spans.append((start, index))
                return spans
            depth -= 1
        elif char == "," and depth == 0:
            spans.append((start, index))
            start = index + 1
        index += 1
    return spans


def _argument_value(code: str, span: Tuple[int, int]) -> Optional[Tuple[str, str]]:
    text = code[span[0]:span[1]].strip()
    while text.startswith("&"):
        text = text[1:].lstrip()
    if not text:
        return None
    if text[0] == '"':
        match = _STRING.match(text)
        return ("literal", match.group(0)[1:-1]) if match else None
    match = re.match(r"[A-Za-z_][A-Za-z_0-9]*\s*$", text)
    if match:
        return ("identifier", match.group(0))
    return None


def _calls(code: str) -> List[Dict[str, Any]]:
    sites: List[Dict[str, Any]] = []
    for match in _CALL.finditer(code):
        sites.append({"callee": match.group(1), "at": match.start(), "open": match.end() - 1})
    for match in _LIBRARY_EVAL_CALL.finditer(code):
        head = code[max(0, match.start() - 40):match.start()].rstrip()
        if head.endswith("library()"):
            sites.append({"callee": LIBRARY_EVAL, "at": match.start(), "open": match.end() - 1})
    return sites


def _base(callee: str) -> str:
    return callee.split("::")[-1].split(".")[-1]


def _is_eval_call(site: Dict[str, Any], roots: Set[str], defined: Set[str]) -> bool:
    """这个调用是不是求值器的调用（未限定名被本地同名函数遮蔽时不算）。"""
    if site["callee"] == LIBRARY_EVAL or _base(site["callee"]) in roots:
        if "::" in site["callee"] or "." in site["callee"]:
            return True
        return _base(site["callee"]) not in defined
    return False


def _forwarders(code: str, sites: List[Dict[str, Any]], functions: List[Dict[str, Any]],
                roots: Set[str]) -> Set[Tuple[str, int]]:
    """形参转发到求值器的本地函数 → (函数名, 形参下标)，多级包装取不动点。"""
    defined = {function["name"] for function in functions}
    forwarders: Set[Tuple[str, int]] = set()
    changed = True
    while changed:
        changed = False
        for function in functions:
            for site in sites:
                if not (function["start"] < site["at"] < function["end"]):
                    continue
                callee = _base(site["callee"])
                spans = _argument_spans(code, site["open"])
                for position, span in enumerate(spans):
                    value = _argument_value(code, span)
                    if value is None or value[0] != "identifier":
                        continue
                    if value[1] not in function["params"]:
                        continue
                    param = function["params"].index(value[1])
                    reaches = _is_eval_call(site, roots, defined) or (callee, param) in forwarders
                    if reaches and (function["name"], param) not in forwarders:
                        forwarders.add((function["name"], param))
                        changed = True
    return forwarders


def _constants(code: str) -> Dict[str, Set[str]]:
    values: Dict[str, Set[str]] = {}
    for match in _CONSTANT.finditer(code):
        values.setdefault(match.group(1), set()).add(match.group(2))
    return values


def _declared_bindings(code: str) -> Set[str]:
    """formula_bindings 的**值**位置；键是读数名，不算公式 id。"""
    values: Set[str] = set()
    for match in _BINDINGS_KEY.finditer(code):
        open_at = match.end()
        if open_at >= len(code) or code[open_at] != "{":
            continue
        end = _brace_end(code, open_at)
        for part in _split_top(code[open_at + 1:end], ","):
            field = _BINDINGS_FIELD.match(part)
            if field:
                values.add(field.group(2))
    for match in _BINDINGS_INSERT.finditer(code):
        if "formula_bindings" in match.group(1):
            values.add(match.group(2)[1:-1])
    for match in _BINDINGS_INDEX.finditer(code):
        if "formula_bindings" in match.group(1):
            values.add(match.group(2)[1:-1])
    for match in _BINDINGS_NESTED.finditer(code):
        values.add(match.group(1)[1:-1])
    return values


def binding_ids(texts: Sequence[str], markers: Sequence[str] = ()) -> Set[str]:
    """模块树文本 → 真正处于绑定位置的 formula_id 集合。

    texts 是调用方选定的生产源模块树文件内容（本函数不自己找文件，扫描面仍由
    纪律的台账声明决定）。markers 是台账为这一行声明的求值器标记，用来把该行的
    求值入口并入根集合。
    """
    code = "\n".join(_code(text) for text in texts)
    roots: Set[str] = set(EVAL_ROOTS)
    roots.add(LIBRARY_EVAL)
    for marker in markers:
        name = marker.split("::")[-1].strip()
        if name:
            roots.add(name)
    roots.update(match.group(1) for match in _LIBRARY_EVAL_ALIAS.finditer(code))
    sites = _calls(code)
    functions = _functions(code)
    defined = {function["name"] for function in functions}
    forwarders = _forwarders(code, sites, functions, roots)
    constants = _constants(code)
    bound = _declared_bindings(code)
    for site in sites:
        callee = _base(site["callee"])
        positions: List[int] = []
        if _is_eval_call(site, roots, defined):
            positions.append(0)
        positions.extend(position for name, position in forwarders if name == callee)
        if not positions:
            continue
        spans = _argument_spans(code, site["open"])
        for position in sorted(set(positions)):
            if position >= len(spans):
                continue
            value = _argument_value(code, spans[position])
            if value is None:
                continue
            if value[0] == "literal":
                bound.add(value[1])
            elif value[1] in constants:
                bound.update(constants[value[1]])
    return bound
