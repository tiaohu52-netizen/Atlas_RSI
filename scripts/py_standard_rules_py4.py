"""PY-4 规则：第二门表达式语言的形态闸（收窄到能力词表命中）。

独立成模块的原因：py_standard_rules_a.py 是闸自己的巨石文件边界（PY-10 对闸
同样成立），PY-4 连同它的 AST 助手迁出后两边都在限内。词表来自 baseline
`py5_literals`（词表是数据不进代码）；规则只对「命中能力词表的表 / 分派链」
触发——op 自己的 API 模式与协议词表合法放行（约束它们只产生成本、不产生
防护，还会激励把词表搬进 JSON 躲闸）。
"""
from __future__ import annotations

import ast
import re
from collections import defaultdict

from py_standard_rules_a import Violation, call_name, node_line, str_const



# --------------------------------------------------------------------------
# PY-2
# --------------------------------------------------------------------------


def _str_seq_ops(node: ast.AST, max_len: int, min_count: int):
    """If node is a sequence literal (or + of them) of >=min_count short strings -> list."""
    parts = []

    def collect(n):
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.BitOr)):
            collect(n.left)
            collect(n.right)
        elif isinstance(n, (ast.Tuple, ast.List, ast.Set)):
            parts.extend(n.elts)
    collect(node)
    strs = [s for s in (str_const(p) for p in parts) if s is not None and len(s) <= max_len]
    if len(strs) >= min_count and len(strs) == len(parts):
        return strs
    return None

def _compares_name(test: ast.AST, var: str) -> bool:
    """`if <var> == "literal"` / `if <var> in {...}` 的分支判定。"""
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return False
    lhs, rhs = test.left, test.comparators[0]
    if not isinstance(lhs, ast.Name) or lhs.id != var:
        return False
    return isinstance(test.ops[0], ast.Eq) and str_const(rhs) is not None or (
        isinstance(test.ops[0], ast.In) and isinstance(rhs, (ast.Set, ast.Tuple, ast.List)))

def _vocab_hit(word: str, vocabulary) -> bool:
    """表成员 / 分支字面量是否命中能力词表（py5_literals）——边界语义与 PY-5 一致。"""
    low = word.lower()
    if not low:
        return False
    for entry in vocabulary:
        entry = entry.lower()
        if not entry:
            continue
        if low == entry or re.search(r"(?:^|[^a-z0-9])%s(?:$|[^a-z0-9])" % re.escape(entry), low) \
                or re.search(r"(?:^|[^a-z0-9])%s(?:$|[^a-z0-9])" % re.escape(low), entry):
            return True
    return False


def scan_py_4(tree: ast.AST, rel: str, max_name_len: int, min_ops: int,
              exclude_names: list, vocabulary=()) -> list:
    """PY-4 收窄到它的真实失败类（2026-11-14）。

    本闸防的是「模块级名字表长成第二门表达式语言 / 按模型名判能力」（selfexpr.py
    的教训）。但它此前的形状规则（≥3 个短字符串）分不清两类东西：

    * **能力名表**：``("q_proj","k_proj","v_proj")``、``("qwen2","llama")``——
      按模型/算子名判能力，是 ATLAS.md 五禁止 #4 的真实形态，必须红；
    * **op 自己的 API 模式 / 协议词表**：``("vector","hvp")``、
      ``("done","failed","skipped")``——分派的是**本 op 自己的行为**，
      与模型无关，正常使用不产生错误。

    对后者加约束只产生成本、不产生防护，还会激励「把词表搬进 JSON 躲闸」
    的反向行为。因此收窄：**表成员或分支字面量至少一个命中能力词表**
    （baseline `py5_literals`，与 PY-5 同源同语义）才触发。词表本身仍在
    baseline JSON 里（词表不是代码，白名单不进闸）。
    """
    out = []
    for stmt in tree.body:
        names = []
        value = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names, value = [stmt.target.id], stmt.value
        elif isinstance(stmt, ast.Assign):
            names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            value = stmt.value
        if value is None or not names or any(n in exclude_names for n in names):
            continue
        strs = _str_seq_ops(value, max_name_len, min_ops)
        if strs and any(_vocab_hit(s, vocabulary) for s in strs):
            out.append(Violation("PY-4", rel, node_line(stmt, 0),
                                 "operator-name table %s = (%s...) at module level"
                                 % (names[0], ",".join(strs[:4]))))
            continue
        if isinstance(value, ast.Dict):
            keys = [str_const(k) for k in value.keys]
            keys = [k for k in keys if k is not None]
            if len(keys) >= min_ops and len(keys) == len(value.keys) \
                    and all(len(k) <= max_name_len for k in keys):
                tn = names[0] if names else "?"
                out.append(Violation("PY-4", rel, node_line(stmt, 0),
                                     "str-keyed dispatch dict %s with %d operator names"
                                     % (tn, len(keys))))
    for fn in (n for n in ast.walk(tree)
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        chain: dict = defaultdict(set)
        for node in ast.walk(fn):
            if isinstance(node, ast.Compare) and len(node.ops) == 1 \
                    and isinstance(node.ops[0], (ast.Eq, ast.In)):
                lhs, rhs = node.left, node.comparators[0]
                literal = str_const(rhs) is not None or (
                    isinstance(rhs, (ast.Set, ast.Tuple, ast.List))
                    and any(str_const(e) is not None for e in rhs.elts))
                if isinstance(lhs, ast.Name) and literal:
                    chain[lhs.id].add(node_line(node, 0))
        for var, lines in chain.items():
            if len(lines) < 3:
                continue
            # 分支字面量不命中能力词表 = 本 op 自己的策略选择（如 first_kv/refresh），
            # 不是「按模型名判能力」；词表命中才继续做分派形态检查。
            literals = set()
            for node in ast.walk(fn):
                if isinstance(node, ast.Compare) and len(node.ops) == 1 \
                        and isinstance(node.ops[0], (ast.Eq, ast.In)) \
                        and isinstance(node.left, ast.Name) and node.left.id == var:
                    if isinstance(node.comparators[0], ast.Constant) \
                            and isinstance(node.comparators[0].value, str):
                        literals.add(node.comparators[0].value)
                    elif isinstance(node.comparators[0], (ast.Set, ast.Tuple, ast.List)):
                        for element in node.comparators[0].elts:
                            literal = str_const(element)
                            if literal is not None:
                                literals.add(literal)
            if not any(_vocab_hit(word, vocabulary) for word in literals):
                continue
            # 只有「不同分支真的调用不同函数」才是按名字分派能力；
            # `if scope == "train": rows = train` 这类数据选择不是第二门语言。
            branch_calls = []
            for node in ast.walk(fn):
                if not isinstance(node, ast.If) or not _compares_name(node.test, var):
                    continue
                called = set()
                for statement in node.body:
                    called.update(call_name(c.func) for c in ast.walk(statement)
                                  if isinstance(c, ast.Call))
                if called:
                    branch_calls.append(frozenset(called))
            if len(set(branch_calls)) >= 2:
                out.append(Violation("PY-4", rel, min(lines),
                                     "%s(): name-dispatch chain, %s == <str> at %d lines"
                                     % (fn.name, var, len(lines))))
    return out

