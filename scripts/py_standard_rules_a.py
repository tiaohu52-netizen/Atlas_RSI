from __future__ import annotations

import ast
from collections import defaultdict
import json
import re
from pathlib import Path
from typing import Any, Iterator, NamedTuple


RULE_IDS = ["PY-%d" % n for n in range(1, 11)] + ["PY-10b"]

DEFAULT_BASELINE = "integration/python_standard_baseline.json"


class Violation(NamedTuple):
    rule: str
    path: str
    line: int
    evidence: str


# --------------------------------------------------------------------------
# baseline / config
# --------------------------------------------------------------------------

def load_baseline(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def cfg_or(baseline: dict, key: str, fallback):
    value = baseline.get(key)
    return fallback if value is None else value


def known_map(baseline: dict) -> dict:
    """(rule, path) -> recorded occurrence count."""
    out: dict = {}
    for entry in cfg_or(baseline, "known_violations", []):
        out[(entry["rule"], entry["path"])] = int(entry["count"])
    return out


# --------------------------------------------------------------------------
# file iteration
# --------------------------------------------------------------------------

def excluded_parts(cfg: dict) -> set:
    return set(cfg_or(cfg, "excludes", ["__pycache__", "tests", "fixtures", ".pytest_cache"]))


def iter_py_files(root: Path, cfg: dict) -> Iterator[Path]:
    excluded = excluded_parts(cfg)
    for name in cfg_or(cfg, "roots", ["atlas_runtime", "python"]):
        base = root / name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(root)
            if any(part in excluded for part in rel.parts):
                continue
            yield path


def iter_py7_json_files(root: Path, cfg: dict) -> Iterator[Path]:
    excluded = excluded_parts(cfg)
    for name in cfg_or(cfg, "py7_json_roots", ["atlas_runtime/schema"]):
        base = root / name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.json")):
            rel = path.relative_to(root)
            if any(part in excluded for part in rel.parts):
                continue
            yield path


# --------------------------------------------------------------------------
# small AST helpers
# --------------------------------------------------------------------------

def dotted(node: ast.AST) -> str:
    """'torch.log_softmax' / 'x.sum' / 'self.opt.step'; '' if not a name chain."""
    parts = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def call_name(func: ast.expr) -> str:
    return dotted(func)


def is_num_const(node: ast.AST, values=(0, 0.0)) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
        and not isinstance(node.value, bool) and node.value in values


def numeric_const(node: ast.AST):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    return None


def str_const(node: ast.AST):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def all_strings_in(node: ast.AST) -> list:
    """Constant strings anywhere inside a subtree, including f-string parts."""
    out = []
    if node is None:
        return out
    for sub in ast.walk(node):
        s = str_const(sub)
        if s is not None:
            out.append(s)
    return out


def node_line(node: ast.AST, default: int) -> int:
    return getattr(node, "lineno", default)


def names_in(node: ast.AST) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


SHAPE_NAME_FALLBACK = r"^(n_|num_|rows|cols|idx|i$|j$|k_|size|count|total|batch|len_|width|height|dim|depth)"

# integer-ish subtree: constants / len() / .shape[..] / .numel() / .size() / shape names
def looks_integer_shape(node: ast.AST, shape_pat: re.Pattern) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) \
            and not isinstance(node.value, bool):
        return True
    if isinstance(node, ast.Name):
        return bool(shape_pat.match(node.id))
    if isinstance(node, ast.Call):
        d = call_name(node.func)
        if d == "len" or d.endswith((".numel", ".size", ".item")):
            return all(looks_integer_shape(a, shape_pat) for a in node.args)
        return False
    if isinstance(node, ast.Subscript):
        base = dotted(node.value)
        return base.endswith(".shape") or base.endswith(".size") or \
            looks_integer_shape(node.value, shape_pat)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult,
                                                            ast.FloorDiv, ast.Mod)):
        return looks_integer_shape(node.left, shape_pat) and looks_integer_shape(node.right, shape_pat)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return looks_integer_shape(node.operand, shape_pat)
    return False


# --------------------------------------------------------------------------
# PY-1
# --------------------------------------------------------------------------

# PY-1 的判据词表只存在 baseline JSON 里（闸头部自称的唯一词表来源）。
# 代码里不再维护第二份字面量名单；要扩展覆盖，改数据文件而不是改这里。
_DISCIPLINE_PATH = (Path(__file__).resolve().parents[1]
                    / "integration" / "python_standard_baseline.json")
_DISCIPLINE = json.loads(_DISCIPLINE_PATH.read_text(encoding="utf-8"))
DERIVED_LEAF_METHODS = set(_DISCIPLINE["py1_derived_leaf_methods"])
DERIVED_QUALIFIED_PREFIX = tuple(_DISCIPLINE["py1_derived_qualified_prefix"])
PERMITTED_PREFIX = tuple(_DISCIPLINE["py1_permitted_prefix"])
#: 张量/数组方法名（数据在 baseline JSON 里）：把值当数组处理 ⇒ 变换，不是读数。
PY1_TENSOR_METHODS = set(_DISCIPLINE.get("py1_tensor_methods", []))
#: 展示用调用（`round(x, n≥1)`）：四舍五入到小数位是给人看的最后一步。
PY1_PRESENTATION_CALLS = tuple(_DISCIPLINE.get("py1_presentation_calls", []))
#: 从值里**取出标量**的调用：不是变换槽（`float(x)` / `int(x)` / `x.item()`）。
SCALAR_EXTRACTIONS = set(_DISCIPLINE.get("py1_scalar_extractions", []))
#: 产出文本的调用（`str(x)` / `repr(x)` / `"...".format(x)`）：展示槽。
PY1_TEXT_PRODUCING = tuple(_DISCIPLINE.get("py1_text_producing_calls", []))
#: 容器写入（`out.append(x)` / `d[k] = x`）：值进了返回结构 ⇒ 读数路径，不是变换槽。
PY1_CONTAINER_WRITES = set(_DISCIPLINE.get("py1_container_writes", []))
#: 逐元素调用（词表在 baseline）：对张量做逐元素算术 ⇒ 变换，不是读数。
#: 归约（`mean`/`sum`/`norm`/`dot`）产出标量读数，**不在此列**。
PY1_ELEMENTWISE_CALLS = set(_DISCIPLINE.get("py1_elementwise_calls", []))


def is_string_valued(node: ast.expr, text_names: tuple = ()) -> bool:
    """这个表达式在 Python 里只能是字符串吗？

    用途：PY-1 把 `a / b` 当派生算术，但 `Path / "models"`（pathlib 拼接）也是 `Div`。
    字符串不可能是数值除法的右操作数（`int / str` 直接 TypeError），所以右侧必然是
    字符串时，这条 `Div` 只可能是路径拼接或字符串格式化——把它记成 L2 派生量是闸门过检，
    会逼人把合法的路径代码改形态绕闸。判定只看形状，不看变量名（PY-5 禁止按名字识别）。

    第二类：整条表达式产出的就是**文本**（人读卡片 `"词表 %.1f 万" % (vs / 10000.0)`、
    `f"{np.mean(v):.3f}"`、`"x=" + str(a / b)`）。PY-1 管的是「进入产物的数值读数」——
    字符串既进不了 bundle 的值，也不参与可比性身份，把展示用的量纲换算记成 L2 派生量
    同样是闸门过检。反面向下仍然成立：`{"mean": float(np.mean(v))}` 不是字符串，照抓。
    """
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    if isinstance(node, ast.Name):
        # 本函数的参数/赋值把这个名字**声明**成 `str`：它就是文本。
        # 靠类型声明而不是变量名判定（PY-5 不许按名字识别）。
        return node.id in text_names
    if isinstance(node, ast.JoinedStr):                      # f"...{x}"
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):   # "…%d" % x
        return is_string_valued(node.left, text_names)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):   # "x=" + str(...)
        return is_string_valued(node.left, text_names) or is_string_valued(node.right, text_names)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "format":
            return True                                      # "…{}".format(x)
        if isinstance(node.func, ast.Name) and node.func.id in {"str", "repr"}:
            return True                                      # str(...) / repr(...)
    return False


def text_valued_names(fn) -> tuple:
    """这个函数里被**声明**为文本的名字：参数标注 `str` / `Optional[str]`，
    以及函数体内 `x: str = …` 这样的带标注赋值。

    为什么需要它：`Path / name`（pathlib 拼接）与 `a / b`（除法）在 AST 上是同一个 `Div`。
    已有的形状判定能认出字面量与 f-string，但 `atlas_runtime/paths.py:_find_named` 的除数是
    形参 `name: str` —— 声明已经说了它是文本，数值除法对文本根本不成立（`int / str` 是
    TypeError），所以这条 `Div` 只可能是路径拼接。按声明判定，不按变量名。

    无标注赋值同样能声明文本：`spec_id = str(...)` 的右式只能是字符串，于是
    `root / spec_id` 仍是路径拼接。要求该名字**每一次**赋值都产文本，任一次数值重赋值
    即取消资格（宁可多报，不可漏报）。
    """
    names = set()
    for arg in list(getattr(fn.args, "posonlyargs", []) or []) \
            + list(fn.args.args) + list(fn.args.kwonlyargs):
        if annotation_is_text(arg.annotation):
            names.add(arg.arg)
    annotated_other = set()
    assigns: dict = {}
    for stmt in ast.walk(fn):
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if annotation_is_text(stmt.annotation):
                names.add(stmt.target.id)
            else:
                annotated_other.add(stmt.target.id)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name):
            assigns.setdefault(stmt.targets[0].id, []).append(stmt.value)
    candidates = {name: values for name, values in assigns.items()
                  if name not in names and name not in annotated_other}
    for _ in range(len(candidates) + 1):
        grown = False
        for name, values in sorted(candidates.items()):
            if name not in names \
                    and all(is_string_valued(v, tuple(sorted(names))) for v in values):
                names.add(name)
                grown = True
        if not grown:
            break
    return tuple(sorted(names))


def module_text_names(tree: ast.AST) -> tuple:
    """模块级 `NAME = "<字符串字面量>"` 常量：它声明的是文本，不是数值。

    为什么需要它：`Path / name` 与 `a / b` 在 AST 上是同一个 `Div`。除数是**模块级
    字符串常量**时，`int / str` 是 TypeError，所以这条 `Div` 只可能是路径拼接或
    文本格式化，不是 L2 派生量。判定按**声明**（模块级字面量赋值）走，不按变量名。
    """
    out = set()
    for stmt in getattr(tree, "body", []):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name) \
                and isinstance(stmt.value, ast.Constant) \
                and isinstance(stmt.value.value, str):
            out.add(stmt.targets[0].id)
    return tuple(sorted(out))


def module_call_paths(tree: ast.AST) -> tuple:
    """类体里 `self.<path> = <Call>(...)` 声明的属性路径 ⇒ 该属性是子模块/对象。

    对它的调用（`self.model.norm(x)`、`self.lm_head(x)`）是**模块前向**，不是统计
    函数；把 LayerNorm 记成 `norm` 派生量是闸门过检。判据是「这个属性被构造出来」
    这一声明事实，不是属性名。
    """
    out = set()
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        # 赋值在 `__init__` 等方法体里，不在类体的直接子语句上。
        for stmt in ast.walk(cls):
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                    and isinstance(stmt.value, ast.Call):
                d = dotted(stmt.targets[0])
                if d.startswith("self."):
                    out.add(d)
    return tuple(sorted(out))


def annotation_is_text(node) -> bool:
    """标注本身是否只可能表示文本：`str` / `Optional[str]` / `Union[str, None]` / `str | None`。

    只看**最外层**容器：`List[Dict[str, Any]]` 不是文本——它含 `str` 只是字典键的
    类型。递归进任意泛型会把每个带 str 键的容器都判成文本，于是 PY-1 把真实读数
    名字（`out` / `values` / `rows`）当文本放过：那是假阴性，不是宽松。
    """
    if isinstance(node, ast.Name):
        return node.id == "str"
    if isinstance(node, ast.Subscript):
        base = node.value
        if isinstance(base, ast.Name) and base.id in ("Optional", "Union"):
            items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            return all(annotation_is_text(item)
                       or (isinstance(item, ast.Constant) and item.value is None)
                       for item in items)
        return False
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):   # str | None
        return annotation_is_text(node.left) or annotation_is_text(node.right)
    return False


TENSOR_LIBRARY_PREFIX = tuple(_DISCIPLINE.get("py1_tensor_library_prefix", []))


def _operand_is_tensor(node: ast.AST, tensor_names: set, tensor_methods: set) -> bool:
    """这个表达式的产物是不是张量/数组（而不是标量读数）。

    判据是**形状**：库调用（`torch.*` / `np.*` / `F.*`）、张量方法链
    （`x.float()` / `x @ y` / `x ** 2`）、张量下标（`delta[0]`）都产张量；
    标量取出（`.item()` / `float(x)` / `int(x)`）沿接收者继续追——它们只是
    把值取出来，不改变被操作对象的张量性。
    """
    if isinstance(node, ast.Name):
        return node.id in tensor_names
    if isinstance(node, ast.Subscript):
        return _operand_is_tensor(node.value, tensor_names, tensor_methods)
    if isinstance(node, ast.Call):
        d = call_name(node.func)
        leaf = d.split(".")[-1] if d else ""
        if isinstance(node.func, ast.Attribute):
            # `.float()` 是张量 dtype 转换（产张量），而 `float(x)` 是标量取出；
            # 两者同名，靠「是不是方法调用」区分。`.item()` 显式取标量 ⇒ False。
            if leaf == "item":
                return False
            if leaf in tensor_methods or d.startswith(TENSOR_LIBRARY_PREFIX):
                return True
            if leaf in SCALAR_EXTRACTIONS:
                return False
            if isinstance(node.func.value, ast.Name) and node.func.value.id in tensor_names:
                return True
            return _operand_is_tensor(node.func.value, tensor_names, tensor_methods)
        if d.startswith(TENSOR_LIBRARY_PREFIX):
            return True
        if leaf in SCALAR_EXTRACTIONS:
            return False              # `float(x)` / `int(x)` 取出标量
        return False
    if isinstance(node, ast.BinOp):
        return (_operand_is_tensor(node.left, tensor_names, tensor_methods)
                or _operand_is_tensor(node.right, tensor_names, tensor_methods))
    if isinstance(node, ast.UnaryOp):
        return _operand_is_tensor(node.operand, tensor_names, tensor_methods)
    if isinstance(node, ast.IfExp):
        return (_operand_is_tensor(node.body, tensor_names, tensor_methods)
                or _operand_is_tensor(node.orelse, tensor_names, tensor_methods))
    if isinstance(node, ast.Compare):
        return _operand_is_tensor(node.left, tensor_names, tensor_methods)
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_operand_is_tensor(e, tensor_names, tensor_methods) for e in node.elts)
    return False


def tensor_valued_names(fn: ast.AST, tensor_methods: set,
                        text_names: tuple = ()) -> set:
    """函数里被赋值为**张量/数组**的名字（来自库调用 / 张量方法链 / 张量运算）。

    为什么需要它：`(grad**2).sum()`、`torch.dot(v, v)`、
    `torch.linalg.vector_norm(resid)`、`total / float(cnt)` 的操作数是张量。
    标量/向量 IR 通道接不住任意大张量，把这些算式记成「待迁 L2」是闸门过检——
    真要迁需要 URI 层支持任意大张量，那是另一个功能。
    """
    out: set = set()
    for arg in list(getattr(fn.args, "posonlyargs", []) or []) \
            + list(fn.args.args) + list(fn.args.kwonlyargs):
        ann = arg.annotation
        if isinstance(ann, ast.Attribute) and ann.attr in ("Tensor", "ndarray"):
            out.add(arg.arg)
        elif isinstance(ann, ast.Name) and ann.id in ("Tensor", "ndarray"):
            out.add(arg.arg)
    assigns = []
    def _annotation_is_tensor(ann: ast.AST) -> bool:
        """标注里是否点名张量类型（`torch.Tensor` / `np.ndarray`，含泛型实参）。"""
        for sub in ast.walk(ann):
            if isinstance(sub, ast.Attribute) and sub.attr in ("Tensor", "ndarray"):
                return True
            if isinstance(sub, ast.Name) and sub.id in ("Tensor", "ndarray"):
                return True
        return False

    for stmt in own_nodes(fn):
        tgt, value = None, None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name):
            tgt, value = stmt.targets[0].id, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) \
                and stmt.value is not None:
            tgt, value = stmt.target.id, stmt.value
            if _annotation_is_tensor(stmt.annotation):
                out.add(tgt)          # 标注本身就是声明：张量
                continue
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            tgt, value = stmt.target.id, stmt.value
        if tgt is not None and value is not None and tgt not in text_names:
            assigns.append((tgt, value))
    # own_nodes 是 DFS（兄弟结点逆序），必须走到不动点：`total = term if ...` 要等
    # `term` 先被认成张量。顺序敏感会让张量名时有时无。
    changed = True
    while changed:
        changed = False
        for tgt, value in assigns:
            if tgt not in out and _operand_is_tensor(value, out, tensor_methods):
                out.add(tgt)
                changed = True
    return out


def py1_derived_ops(expr: ast.expr, shape_pat: re.Pattern, text_names: tuple = (),
                     module_calls: tuple = (), tensor_names: set = None,
                     tensor_methods: set = None) -> list:
    """Return evidence tokens for derived math inside expr (empty => not derived).

    整条表达式产出文本时（`"…%.1f" % (a/b)`、`f"{np.mean(v)}"`）没有派生**读数**：
    里面那点算术是把数换算成给人看的量纲，不是进产物的值。见 `is_string_valued`。

    `module_calls` 是「类体里 `self.<path> = <Call>(...)` 声明出来的属性路径」：
    对它的调用是**子模块/对象调用**（`self.model.norm(x)` 是 LayerNorm，不是
    `np.linalg.norm`），不是统计函数。按声明判定，不按属性名判定。
    """
    if is_string_valued(expr, text_names):
        return []
    tensor_names = tensor_names or set()
    tensor_methods = tensor_methods if tensor_methods is not None else PY1_TENSOR_METHODS
    hits = []
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Call):
            d = call_name(sub.func)
            leaf = d.split(".")[-1] if d else ""
            if d in module_calls:
                continue
            if leaf in PY1_ELEMENTWISE_CALLS and (
                    (isinstance(sub.func, ast.Attribute)
                     and _operand_is_tensor(sub.func.value, tensor_names, tensor_methods))
                    or any(_operand_is_tensor(a, tensor_names, tensor_methods)
                           for a in sub.args)):
                continue          # 张量逐元素算术 = 变换
            # G6 只作用于**逐元素**算术（Div/Pow 与逐元素调用）：张量乘除是变换。
            # 归约（`.mean()` / `.sum()` / `norm` / `dot`）产出标量读数，仍要抓——
            # `hit.mean()` 是可迁的 L2，不能因为操作数是张量就放过。
            if "." in d and leaf in DERIVED_LEAF_METHODS:
                hits.append(d)
            elif any(d.startswith(p) or ("." + d).startswith(p) or d == p.rstrip(".")
                     for p in DERIVED_QUALIFIED_PREFIX):
                hits.append(d)
        elif isinstance(sub, ast.BinOp):
            if isinstance(sub.op, ast.Div) and not (
                    looks_integer_shape(sub.left, shape_pat)
                    and looks_integer_shape(sub.right, shape_pat)):
                if not is_string_valued(sub.right, text_names) and not (
                        _operand_is_tensor(sub.left, tensor_names, tensor_methods)
                        or _operand_is_tensor(sub.right, tensor_names, tensor_methods)):
                    hits.append("/")
            elif isinstance(sub.op, ast.Pow) and not (
                    looks_integer_shape(sub.left, shape_pat)
                    and looks_integer_shape(sub.right, shape_pat)):
                if not (_operand_is_tensor(sub.left, tensor_names, tensor_methods)
                        or _operand_is_tensor(sub.right, tensor_names, tensor_methods)):
                    hits.append("**")
    # drop hits that are wholly inside a permitted-digest call? keep simple: if the only
    # hits come from a hashlib chain, they cannot occur anyway (leaf names differ).
    return hits


def _is_transform_sink(call: ast.Call, tensor_methods: set, presentation: tuple,
                       text_producing: tuple = (), container_writes: set = None) -> bool:
    """这个调用是不是「变换/展示」槽（把值当数组处理，或只用于人读展示）。

    判据只看调用的**形状**（是不是张量方法、是不是带小数位的 round），不看变量名。
    标量取出（`float(x)` / `int(x)` / `x.item()`）不是槽——那是读数的最后一步。
    """
    d = call_name(call.func)
    leaf = d.split(".")[-1] if d else ""
    if isinstance(call.func, ast.Attribute):
        if container_writes and leaf in container_writes:
            return False          # 容器写入 = 值进了返回结构，是读数路径
        if leaf in tensor_methods:
            return True
        if leaf in SCALAR_EXTRACTIONS:
            return False
        return True                       # 其余方法调用 = 对该对象做变换
    if leaf in SCALAR_EXTRACTIONS:
        return False
    if leaf in presentation:
        ndigits = call.args[1] if len(call.args) > 1 else next(
            (k.value for k in call.keywords if k.arg == "ndigits"), None)
        floor = numeric_const(ndigits)
        return floor is not None and floor >= 1
    if leaf in text_producing:
        return True
    return True                           # 普通函数调用 = 变换，不是读数


def sink_only_names(fn: ast.AST, tensor_methods: set, presentation: tuple,
                    text_producing: tuple = (), text_names: tuple = (),
                    container_writes: set = None) -> set:
    """「所有使用处都在变换/展示槽里」的名字 ⇒ 它不是读数。

    典型：`g_mean = g_sum / n`（张量均值，随后 `.square()`/送进 SVD）、
    `deq = q / 127.0 * amax`（反量化）、`dx = 1.0/max(1, nb-1)`（场景坐标，
    只被 `round(..., 4)` 消费）、`spacing`（只出现在 `round(...,4)` 与人读
    `"%.2f" % spacing` 里）。反面向下：同一个名字只要有一处**不是**槽
    （`float(x)`、返回结构里的数值位），就算读数，照抓。
    """
    parents: dict = {}
    stack = [fn]
    while stack:
        cur = stack.pop()
        for child in ast.iter_child_nodes(cur):
            parents[id(child)] = cur
            stack.append(child)
    sinked: set = set()
    reading: set = set()
    for node in own_nodes(fn):
        if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)):
            continue
        cur = node
        while True:
            if is_string_valued(cur, text_names):
                sinked.add(node.id)      # 在字符串上下文里 = 展示
                break
            parent = parents.get(id(cur))
            if parent is None:
                reading.add(node.id)      # 不在任何调用里 ⇒ 读数使用
                break
            if isinstance(parent, ast.Call):
                if _is_transform_sink(parent, tensor_methods, presentation, text_producing,
                                    container_writes):
                    sinked.add(node.id)
                else:
                    reading.add(node.id)
                break
            cur = parent
    return sinked - reading


def reading_names_in(node: ast.AST, text_names: tuple, out: set) -> None:
    """收集「作为数值读数到达 return」的名字。

    只出现在**字符串子表达式**里的名字是展示换算（人读卡片），不是进产物的读数：
    `v = n / 1e8; return "%.2f 亿" % (v, unit)` 里那个 `Div` 只把数换算成给人看的
    量纲。判据是「这个名字在 return 里是否处于字符串上下文」，不是变量名。
    反面向下成立：`{"mean": mean_loss}` 里的 `mean_loss` 仍然算读数。
    """
    if is_string_valued(node, text_names):
        return
    if isinstance(node, ast.Name):
        out.add(node.id)
        return
    for child in ast.iter_child_nodes(node):
        reading_names_in(child, text_names, out)


def own_nodes(fn: ast.AST):
    """只遍历本函数体，不把嵌套函数/类里的语句算进外层作用域。

    嵌套定义有自己的作用域；把它们的局部变量 taint 到外层 return 会把模型
    前向里的 `self.model.norm(x)`（LayerNorm 模块）误报成统计派生量。
    """
    stack = [fn]
    while stack:
        current = stack.pop()
        yield current
        for child in ast.iter_child_nodes(current):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            stack.append(child)


def _module_forward_functions(tree: ast.AST) -> set:
    """`forward` 是 nn.Module 子类的**协议方法**：它实现被测模型的前向本身，不是
    测量读数的推导。PY-1 对它豁免的判定是声明形状（类基类名的末段是 ``Module``），
    不看文件、不看调用方、不按变量名（PY-5）：非 Module 类的同名方法、以及
    ``op_*`` 读数路径里的派生算术照抓 —— 豁免不许成为绕闸的口子。
    """
    forwards = set()
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        if not any(getattr(b, "attr", getattr(b, "id", "")).endswith("Module")
                   for b in cls.bases):
            continue
        for stmt in cls.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "forward":
                forwards.add(stmt)
    return forwards


def scan_py_1(tree: ast.AST, rel: str) -> list:
    out = []
    module_forwards = _module_forward_functions(tree)
    funcs = [n for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
             and n not in module_forwards]
    shape_pat = re.compile(SHAPE_NAME_FALLBACK)
    module_text = module_text_names(tree)
    module_calls = module_call_paths(tree)
    for fn in funcs:
        tainted: dict = {}      # name -> (derivation lineno, ops)
        edges: list = []        # (src names -> tgt name)
        # 声明成 str 的名字（形参/局部标注）+ 模块级字符串常量：其 `Div` 是路径拼接。
        text_names = text_valued_names(fn) + module_text
        tensor_names = tensor_valued_names(fn, PY1_TENSOR_METHODS, text_names)
        returned_ids: set = set()
        for stmt in own_nodes(fn):
            if isinstance(stmt, ast.Return):
                # direct-return 检查不依赖赋值污染：零赋值的函数也必须查。
                # 旧实现把它放在 `if not tainted: continue` 之后，于是
                # `return x.mean()` 这种函数永远不被检查（闸文档却声称会抓）。
                if stmt.value is not None:
                    reading_names_in(stmt.value, text_names, returned_ids)
                    direct = py1_derived_ops(stmt.value, shape_pat, text_names, module_calls,
                                              tensor_names, PY1_TENSOR_METHODS)
                    if direct:
                        out.append(Violation("PY-1", rel, node_line(stmt, fn.lineno),
                                             "%s(): derived op(s) %s computed directly in "
                                             "return expression" % (fn.name, sorted(set(direct)))))
                continue
            tgt_one, value = None, None
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                tgt_one, value = stmt.target.id, stmt.value
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and \
                    isinstance(stmt.targets[0], ast.Name):
                tgt_one, value = stmt.targets[0].id, stmt.value
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and \
                    isinstance(stmt.targets[0], ast.Subscript) and \
                    isinstance(stmt.targets[0].value, ast.Name):
                tgt_one, value = stmt.targets[0].value.id, stmt.value
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                tgt_one, value = stmt.target.id, stmt.value
            if tgt_one is not None and value is not None and isinstance(value, ast.Call) \
                    and call_name(value.func).startswith(PERMITTED_PREFIX):
                continue
            if tgt_one is not None and value is not None and is_string_valued(value, text_names):
                continue          # 这条赋值产出的是文本，不是读数：不记污染也不传边
            if tgt_one is not None and value is not None:
                ops = py1_derived_ops(value, shape_pat, text_names, module_calls,
                                      tensor_names, PY1_TENSOR_METHODS)
                if ops:
                    uniq = sorted(set(ops))
                    if tgt_one in tainted:
                        prev = tainted[tgt_one][1]
                        tainted[tgt_one] = (tainted[tgt_one][0], sorted(set(prev) | set(uniq)))
                    else:
                        tainted[tgt_one] = (node_line(stmt, fn.lineno), uniq)
                # propagation edge: value names -> target container/alias
                srcs = names_in(value) - {tgt_one}
                if srcs:
                    edges.append((srcs, tgt_one))
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                d = call_name(stmt.value.func)
                leaf = d.split(".")[-1] if d else ""
                if leaf in {"append", "extend", "update", "add", "setdefault", "insert"} \
                        and isinstance(stmt.value.func, ast.Attribute) \
                        and isinstance(stmt.value.func.value, ast.Name):
                    srcs = set()
                    for a in stmt.value.args:
                        srcs |= names_in(a)
                    for kw in stmt.value.keywords:
                        srcs |= names_in(kw.value)
                    tgt = stmt.value.func.value.id
                    srcs -= {tgt}
                    if srcs:
                        edges.append((srcs, tgt))
        if not tainted:
            continue
        # 只在变换/展示槽里消费的名字不是读数：它不该被报，也不该把污染
        # 传给下游（`dx` → `out`、`xn` → `idx` → `codes` 都是这种链）。
        sink_only = sink_only_names(fn, PY1_TENSOR_METHODS, PY1_PRESENTATION_CALLS,
                                  PY1_TEXT_PRODUCING, text_names,
                                  PY1_CONTAINER_WRITES)
        for name in list(tainted):
            if name in sink_only:
                del tainted[name]
        if not tainted:
            continue
        for _ in range(3):  # bounded taint propagation through aliases/containers
            added = False
            for srcs, tgt in edges:
                if tgt in tainted or tgt in sink_only:
                    continue
                for s in srcs:
                    if s in tainted:
                        tainted[tgt] = tainted[s]
                        added = True
                        break
            if not added:
                break
        for name, (lineno, ops) in sorted(tainted.items(), key=lambda kv: kv[1][0]):
            if name in returned_ids:
                out.append(Violation("PY-1", rel, lineno,
                                     "%s(): derived op(s) %s on '%s' flow into return"
                                     % (fn.name, ",".join(ops), name)))
    return out
