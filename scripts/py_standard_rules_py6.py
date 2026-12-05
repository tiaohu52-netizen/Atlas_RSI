"""PY-6 判据：零替身折叠（no missing-value folding）的识别与五类中性元豁免。

独立成模块的原因：闸文件自身受 PY-10 行数上限约束，PY-6 连同它的阈值常量、AST
助手与扫描入口一并迁出后两边都在限内。规则模块族的形态与 py_standard_rules_py4.py
一致：一条规则的常量、助手与 scan_py_<n> 入口同处一个模块，闸只保留驱动与报告。
"""
from __future__ import annotations

import ast
import re

from atlas_runtime.py_discipline import declared

from py_standard_rules_a import Violation, call_name, is_num_const, node_line


# --------------------------------------------------------------------------
# PY-6
# --------------------------------------------------------------------------

PY6_ZEROS = (0, 0.0)
#: 单位元调用：零是这些归约的中性元，不是对缺测的断言。
PY6_NEUTRAL_CALLS = ("sum", "fsum", "max", "min", "any", "all")
#: 结构槽：这些键指向索引/切片/轴/层，零是它们的中性元。
PY6_SLOT_KEYS = ("start", "stop", "axis", "layer", "level", "offset", "stride", "index", "position", "pad")
#: 具名缺失词：零替身随即升级成这些具名错误时，数值不以测量身份逃逸。
#: 中英文同表：英文词覆盖英文消息，中文词覆盖本仓以中文为主的拒绝诊断；
#: 中文词取自本仓 raise 文本的实测词频，不是凭印象的通用词表。
PY6_MISSING_TOKENS = (
    "missing", "unsupported", "needs_backend", "undetermined",
    "缺失", "缺少", "没有", "未声明", "不可用", "不支持", "不存在", "未知", "缺",
)
#: 单字中文词元的右侧词界否决字：「缺省」是本仓对「默认值」的称法，
#: 把零折成默认值正是这条规则要抓的形态，不能因为消息里出现「缺」就豁免。
#: 实测：扫过的 raise 文本里「缺」的右侧邻字无一落在否决表内。
PY6_CJK_SINGLE_VETO = frozenset("省")


def _py6_leaf(func: ast.expr) -> str:
    """调用的末段名字（a.b.get -> get）。"""
    name = call_name(func)
    return name.split(".")[-1] if name else ""


def _py6_root(expr: ast.expr) -> str:
    """穿透 Attribute / Subscript / Call 取最内层 Name。"""
    node = expr
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        if isinstance(node, ast.Attribute):
            node = node.value
        elif isinstance(node, ast.Subscript):
            node = node.value
        else:
            node = node.func
    return node.id if isinstance(node, ast.Name) else ""


def _py6_key_of(expr: ast.expr):
    """取值表达式读的字符串字段名（.get("k") / ["k"]）。"""
    if isinstance(expr, ast.Call) and _py6_leaf(expr.func) == "get" and expr.args:
        first = expr.args[0]
        return first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None
    if isinstance(expr, ast.Subscript):
        key = expr.slice
        return key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else None
    return None


def _py6_parents(tree: ast.AST) -> dict:
    parent = {}

    def walk(node, up):
        parent[id(node)] = up
        for child in ast.iter_child_nodes(node):
            walk(child, node)

    walk(tree, None)
    return parent


def _py6_bind(value: ast.expr):
    """赋值的来源类别：只有结构投影（下标）继续传播通道身份。"""
    if isinstance(value, ast.Subscript):
        return ("sub", _py6_root(value))
    if isinstance(value, ast.Call):
        return ("call", "")
    return ("other", "")


def _py6_scopes(tree: ast.AST) -> dict:
    """作用域表：id(函数) -> [入参名, 名字绑定, 外层作用域]；0 是模块作用域。"""
    scopes = {0: [set(), {}, None]}

    def walk(node, current):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            params = {a.arg for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)}
            for extra in (args.vararg, args.kwarg):
                if extra is not None:
                    params.add(extra.arg)
            scopes[id(node)] = [params, {}, current]
            current = id(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    scopes[current][1].setdefault(target.id, []).append(_py6_bind(node.value))
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            scopes[current][1].setdefault(node.target.id, []).append(("aug", ""))
        elif isinstance(node, (ast.For, ast.AsyncFor)) and isinstance(node.target, ast.Name):
            kind = "for_sub" if isinstance(node.iter, ast.Subscript) else "for_other"
            scopes[current][1].setdefault(node.target.id, []).append((kind, _py6_root(node.iter)))
        for child in ast.iter_child_nodes(node):
            walk(child, current)

    walk(tree, 0)
    return scopes


def _py6_scope_of(node: ast.AST, scopes: dict, parent: dict) -> int:
    up = parent.get(id(node))
    while up is not None:
        if id(up) in scopes:
            return id(up)
        up = parent.get(id(up))
    return 0


def _py6_is_none(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _py6_guard_name(test: ast.AST, want: str) -> str:
    """`x is None` / `x is not None` 守卫里的名字；And/Or 组合只认能成立的那一侧。"""
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        op_cls = ast.IsNot if want == "not" else ast.Is
        if isinstance(test.ops[0], op_cls) and isinstance(test.left, ast.Name) \
                and _py6_is_none(test.comparators[0]):
            return test.left.id
        return ""
    if isinstance(test, ast.BoolOp):
        # `if x is not None and y:` 的分支里 x 非 None；`if x is None or y is None: raise`
        # 之后两者都非 None。反过来（or 证明非 None / and 证明 None）不成立。
        want_and = isinstance(test.op, ast.And)
        if want == "not" and not want_and:
            return ""
        if want == "none" and want_and:
            return ""
        for value in test.values:
            name = _py6_guard_name(value, want)
            if name:
                return name
    return ""


def _py6_always_exits(body: list) -> bool:
    """该块的每条路径都离开函数（raise/return/break/continue）。"""
    if not body:
        return False
    last = body[-1]
    if isinstance(last, (ast.Raise, ast.Return, ast.Break, ast.Continue)):
        return True
    if isinstance(last, ast.If):
        return _py6_always_exits(last.body) and _py6_always_exits(last.orelse)
    return False


def _py6_top_level(stmt: ast.AST, parent: dict) -> bool:
    """守卫直接挂在函数体上（不藏在条件/循环/异常块里）。"""
    up = parent.get(id(stmt))
    while up is not None:
        if isinstance(up, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return True
        if isinstance(up, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With,
                          ast.AsyncWith)):
            return False
        up = parent.get(id(up))
    return False


def _py6_in_block(node: ast.AST, holder: ast.AST, block: list, parent: dict) -> bool:
    """node 是否位于 holder 的指定分支（block）里：守卫只对那个分支成立。"""
    up = parent.get(id(node))
    while up is not None and up is not holder:
        up = parent.get(id(up))
    if up is None:
        return False
    child = node
    while parent.get(id(child)) is not holder:
        child = parent.get(id(child))
    return any(child is item for item in block)


def _py6_none_guards(tree: ast.AST, scopes: dict, parent: dict) -> dict:
    """按函数作用域收集「作者已显式证明该名字非 None」的守卫。

    只有三种形态算数，且必须与折叠点同函数：
      (a) 函数体顶层的 `assert x is not None`        → 其后语句；
      (b) 函数体顶层的 `if x is None:` 且分支必然退出 → if 之后的语句；
      (c) `if x is not None:` 的分支内部，或 `if x is None: ... else:` 的 else 分支内部。

    这不是「是入参就算豁免」：Python 入参可以是 None，`x or 0` 正是把缺失折成 0；
    只有作者在同函数内显式承担了非 None 前提，调用方通道才成立。
    """
    guards = {}

    def add(scope: int, name: str, kind: str, holder: ast.AST, block) -> None:
        guards.setdefault(scope, []).append((kind, name, holder, block))

    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assert, ast.If, ast.While)):
            continue
        scope = _py6_scope_of(node, scopes, parent)
        if isinstance(node, ast.Assert):
            name = _py6_guard_name(node.test, "not")
            if name and _py6_top_level(node, parent):
                add(scope, name, "after", node, None)
            continue
        name = _py6_guard_name(node.test, "none")
        if name:
            if isinstance(node, ast.If) and _py6_always_exits(node.body) \
                    and _py6_top_level(node, parent):
                add(scope, name, "after", node, None)
            elif isinstance(node, ast.If) and node.orelse \
                    and not _py6_always_exits(node.body):
                add(scope, name, "inside", node, node.orelse)
            continue
        name = _py6_guard_name(node.test, "not")
        if name:
            add(scope, name, "inside", node, node.body)
    return guards


def _py6_guarded(name: str, scope: int, guards: dict, site: ast.AST, parent: dict) -> bool:
    """同函数内是否存在覆盖该折叠点的显式非 None 守卫。"""
    line = getattr(site, "lineno", 0)
    for kind, guard_name, holder, block in guards.get(scope, ()):
        if guard_name != name:
            continue
        if kind == "after":
            if getattr(holder, "end_lineno", holder.lineno) <= line:
                return True
        elif _py6_in_block(site, holder, block, parent):
            return True
    return False


def _py6_is_channel(name: str, scope: int, scopes: dict, guards: dict, site: ast.AST,
                    site_scope: int, parent: dict, seen=None, depth: int = 0) -> bool:
    """调用方通道：**经显式非 None 守卫**的入参，或由它经下标/迭代投影而来。

    W162（2026-12-05）：旧判据把「是入参」本身当豁免，于是 `def f(x): return x or 0`
    被判为中性——而 Python 入参可以是 None，这正是把缺失折成 0。现在入参只有在同一
    函数内被显式证明非 None（assert / 必然退出的 is-None 分支 / is-not-None 分支）时
    才成立；投影沿用同一根判据。跨作用域（闭包引用外层形参）不豁免：外层守卫不支配
    内层函数的调用时刻。计算调用本身仍打断传播。
    """
    if not name or depth > 6:
        return False
    seen = set() if seen is None else seen
    if name in seen:
        return False
    seen.add(name)
    while scope is not None:
        params, binds, up = scopes[scope]
        if name in params:
            if scope != site_scope:
                return False
            return _py6_guarded(name, scope, guards, site, parent)
        if name in binds:
            for kind, base in binds[name]:
                if kind in ("sub", "for_sub", "for_other") and _py6_is_channel(
                        base, scope, scopes, guards, site, site_scope, parent, seen, depth + 1):
                    return True
            return False
        scope = up
    return False

def _py6_text(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:  # pragma: no cover - 旧解析器没有 unparse
        return ""


def _py6_is_cjk(ch: str) -> bool:
    code = ord(ch)
    return 0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF


def _py6_token_hit(token: str, text: str) -> bool:
    """缺失词元在诊断文本里的命中判定。

    英文词元按标识符边界匹配：needs_backend 命中「needs_backend: …」，但不命中
    needs_backend_v2 这种更长标识符里的片段。
    中文没有标识符边界，分两档：两字以上的词元自身已经承担消歧，按字面命中；
    单字词元「缺」按「字面 + 右侧词界否决」判定——「缺省」是本仓对「默认值」的
    称法，「缺省」里的「缺」是另一个词的首字，不算缺失诊断；其余右侧邻字
    （「缺 字段」/「缺这些权重」/「缺值」）都是缺失诊断。
    """
    if not token:
        return False
    if _py6_is_cjk(token[0]):
        if len(token) > 1:
            return token in text
        start = text.find(token)
        while start >= 0:
            nxt = text[start + 1:start + 2]
            if nxt not in PY6_CJK_SINGLE_VETO:
                return True
            start = text.find(token, start + 1)
        return False
    pattern = r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(token)
    return re.search(pattern, text) is not None


def _py6_raise_near(node: ast.AST, parent: dict) -> bool:
    """零替身在同一块的后 5 条语句里被升级为具名缺失错误。"""
    stmt = node
    while stmt is not None and not isinstance(stmt, ast.stmt):
        stmt = parent.get(id(stmt))
    if stmt is None:
        return False
    holder = parent.get(id(stmt))
    while holder is not None and not isinstance(getattr(holder, "body", None), list):
        holder = parent.get(id(holder))
    body = getattr(holder, "body", None)
    if not isinstance(body, list):
        return False
    index = next((i for i, item in enumerate(body) if item is stmt), None)
    if index is None:
        return False
    for follow in body[index + 1:index + 6]:
        for sub in ast.walk(follow):
            if isinstance(sub, ast.Raise) and sub.exc is not None:
                text = _py6_text(sub.exc)
                if any(_py6_token_hit(token, text) for token in PY6_MISSING_TOKENS):
                    return True
    return False


def _py6_slot(node: ast.AST, parent: dict, key) -> bool:
    """零替身是索引/切片/轴的槽位中性元。"""
    if key in PY6_SLOT_KEYS:
        return True
    up = parent.get(id(node))
    for _ in range(5):
        if up is None:
            return False
        if isinstance(up, ast.Slice):
            return True
        if isinstance(up, ast.Subscript) and any(item is node for item in ast.walk(up.slice)):
            return True
        if isinstance(up, ast.Call) and _py6_leaf(up.func) in ("range", "slice") and \
                any(item is node for item in up.args):
            return True
        if isinstance(up, ast.stmt):
            return False
        up = parent.get(id(up))
    return False


def _py6_identity(node: ast.AST, parent: dict, root: str) -> bool:
    """零替身是加法/计数代数的单位元（累加进同一映射，或运行总量）。"""
    up = parent.get(id(node))
    if isinstance(up, ast.Call) and _py6_leaf(up.func) in PY6_NEUTRAL_CALLS and \
            any(item is node for item in up.args):
        return True
    for _ in range(3):
        if up is None:
            return False
        if isinstance(up, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = up.targets if isinstance(up, ast.Assign) else [up.target]
            for target in targets:
                if isinstance(target, ast.Subscript) and _py6_root(target.value) == root:
                    return True
                if isinstance(up, ast.AugAssign) and isinstance(target, ast.Name):
                    return True
            return False
        if isinstance(up, ast.stmt):
            return False
        up = parent.get(id(up))
    return False


def _py6_length(node: ast.AST, key) -> bool:
    """零替身是「没有 cache 时长度为零」的长度语义。"""
    if isinstance(key, str) and "length" in key:
        return True
    if isinstance(node, ast.BoolOp):
        for value in node.values:
            if isinstance(value, ast.Call) and "length" in _py6_leaf(value.func):
                return True
    return False


def _py6_neutral(expr: ast.expr, node: ast.AST, parent: dict, scopes: dict, guards: dict,
                 key) -> bool:
    """零替身是否属于单位元/协议默认/具名缺失/长度这四类非折叠语义。"""
    if _py6_length(node, key) or _py6_raise_near(node, parent):
        return True
    if _py6_slot(node, parent, key):
        return True
    root = _py6_root(expr)
    if _py6_identity(node, parent, root):
        return True
    scope = _py6_scope_of(node, scopes, parent)
    return _py6_is_channel(root, scope, scopes, guards, node, scope, parent)


def _py6_get(node: ast.Call, parent: dict, scopes: dict, guards: dict):
    if len(node.args) != 2:
        return None
    default = node.args[1]
    if not is_num_const(default, PY6_ZEROS):
        return None
    key = node.args[0].value if isinstance(node.args[0], ast.Constant) and \
        isinstance(node.args[0].value, str) else None
    if _py6_neutral(node.func.value, node, parent, scopes, guards, key):
        return None
    return ".get(k, %r) zero substitute for an absent value" % (default.value,)


def _py6_nan_fill(node: ast.Call, parent: dict, scopes: dict, guards: dict):
    return "call %s()" % call_name(node.func)


#: 叶子名 ⇒ 处理函数。查表，不是 name-dispatch 链——PY-4 对闸自己同样成立。
#: 名字表来自 baseline JSON（py6_nan_fill_calls），函数只有一份实现。
_PY6_RULES = {"get": _py6_get}
_PY6_RULES.update({name: _py6_nan_fill
                   for name in declared('py_standard_gate.PY6_NAN_FILL')})


def scan_py_6(tree: ast.AST, rel: str) -> list:
    out = []
    parent = _py6_parents(tree)
    scopes = _py6_scopes(tree)
    guards = _py6_none_guards(tree, scopes, parent)
    for node in ast.walk(tree):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            for a, b in zip(node.values, node.values[1:]):
                if (is_num_const(b) and not isinstance(a, ast.Constant)) or \
                        (is_num_const(a) and not isinstance(b, ast.Constant)):
                    expr = a if not isinstance(a, ast.Constant) else b
                    if _py6_neutral(expr, node, parent, scopes, guards, _py6_key_of(expr)):
                        continue
                    out.append(Violation("PY-6", rel, node_line(node, 0),
                                         "missing-value fold: ... or 0"))
        elif isinstance(node, ast.Call):
            handler = _PY6_RULES.get(_py6_leaf(node.func))
            if handler is not None:
                message = handler(node, parent, scopes, guards)
                if message:
                    out.append(Violation("PY-6", rel, node_line(node, 0), message))
    return out
