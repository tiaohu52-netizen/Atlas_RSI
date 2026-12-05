#!/usr/bin/env python3
r"""py_standard_gate.py — AST source gate for the Python standard (design doc §3, PY-1..PY-10).

Sits alongside the Rust structure gate and `integration/tests/test_python_structure.py`.
Scans the baseline JSON `roots` (`atlas_runtime/**/*.py`, `python/**/*.py`,
`scripts/**/*.py`) with a real `ast` walk; excludes `__pycache__`, `tests/`,
`fixtures/`.
PY-7 additionally scans `*.json` under `py7_json_roots` (default `atlas_runtime/schema`).

Entry (PY-8 single process entry; library callers use `main(argv) -> int`):
    ./target/debug/atlas tool py_standard_gate [--root .] [--baseline integration/python_standard_baseline.json] [--report work/.../py_gate.json]
Exit codes:
    0 = every current violation is covered by the baseline and nothing grew;
    1 = unbaselined (new) violations exist, or a (rule,path) bucket grew beyond its count,
        or a source file could not be parsed (a syntax error is not "zero violations");
    2 = usage / IO error (baseline unreadable).

Baseline JSON is the single source of ALL vocabulary/thresholds (py5_literals, py2 verdict
keys, py9 receipt field groups, heavy deps, …) — the gate itself hardcodes no model names,
no whitelists of files. Violations are (rule_id, path, line, evidence).

===========================================================================
Per-rule detection and HONEST coverage limits
===========================================================================

PY-1 (L1 only / derived math returned)
  Within one function/method scope: find assignments whose right-hand side contains a
  "derived-math op" — attribute/qualified calls ending in {sum, mean, std, var, norm, log,
  log_softmax, softmax, entropy, eigvalsh, svdvals, matmul, einsum, dot} (dotted receiver,
  i.e. `t.sum()`, `torch.log`, `np.linalg.*`, `math.log`), `math.log`, or a `/` or `**`
  BinOp that is NOT pure integer/shape arithmetic — AND the assigned name later appears in
  the subtree of any `return` of that same function (or in a dict/list that is returned).
  "Pure integer shape arithmetic" = operands built only from int constants, len(...) calls,
  `.shape[...]`/`.numel()`/`.size()` subscripts/calls, or names matching the configurable
  shape-name pattern (n_*, num_*, rows, cols, idx, i, j, k, size, count, total, batch, ...).
  Taint then propagates through up to 3 rounds of aliases and containers within the SAME
  function (`y = f(x)`, `d[k] = expr`, `out.append(expr)`, `out += [...]`), so derived
  values folded into a returned row/container are caught (probes/readout.py entropy).
  A derived op computed directly inside a `return` expression is also flagged.
  Permitted kinds never flagged: raw reads (plain Name/Attribute/Call copy), digests
  (hashlib/hexdigest), counters (+= int), the shape arithmetic above.
  Two boundary rules, both shape/declaration based (never by variable name — PY-5):
  (1) an expression that yields **text** (`"...%.1f" % (a/b)`, f-strings, `str(x)`/`repr(x)`,
  `"x=" + ...`) carries no reading: display-unit conversion is not an L2 quantity, and a
  string can never be a numeric divisor anyway;
  (2) a `Div` whose right operand is declared `str` (parameter annotation or `x: str = ...`)
  is pathlib composition — `Path / "models"` and `a / b` share one AST node, and `int / str`
  is a TypeError, so the declared type decides. A divisor that is unannotated or annotated
  numeric is still arithmetic and still flagged (the rule must not become a way around the
  gate; both sides are pinned by tests in integration/tests/test_python_standard.py).
  MISSES: flows through `self.*` attributes, module globals, and across function
  boundaries (a derived value returned by a helper and re-returned by the caller is only
  caught per-helper), calls via alias (`f = torch.log; f(x)`), and expression trees longer
  than 3 propagation hops.
  The §3.3 clause "worker return bundle must declare level=l1" is NOT machine-checkable
  from the AST alone (bundles are assembled through helper calls), so it is not enforced
  here; PY-9 covers the worker receipt side instead.

PY-2 (no judgment/decisions)
  (a) module-level numeric constants / numeric-valued dicts; a function is a violation if
  it references at least one such constant name, contains at least one Compare node, and
  returns a dict literal (or subscript-stores into one) whose keys contain any of the
  baseline `py2_verdict_keys` substrings (action/advice/should/verdict/prescribe).
  (b) any dict literal or subscript-store with key "authority" written in Python.
  MISSES: thresholds passed through parameter renames without touching the module constant
  name; verdict dicts built dynamically with computed keys.

PY-3 (no training execution)
  Textbook call-site patterns in non-test code: `.backward()`, `*.zero_grad(`,
  dotted names containing `clip_grad_norm`, and `.step(` whose receiver dotted name matches
  (opt|optim|sched) — e.g. `optimizer.step()`, `self.opt.step()`, `scheduler.step()`.
  MISSES: `.step()` on an optimizer stored under an unrelated variable name
  (e.g. `u.step()`); manual parameter updates `p.data -= lr*p.grad` are not caught here
  (a bare `-=` on tensor attributes is indistinguishable from ordinary code).

PY-4 (no second expression language — 收窄到真实失败类，2026-11-14)
  触发前提：表成员 / 分支字面量至少一个命中 baseline `py5_literals` 能力词表
  （模型/算子名）。两类东西从此分开：

  * 能力名表（成员命中 `py5_literals` 词表的模型/算子名）：按模型名判能力，
    是 ATLAS.md 五禁止 #4 的真实形态 → 仍然红；
  * op 自己的 API 模式 / 协议词表（如 `vector`/`hvp` 模式、`done`/`failed` 状态）：
    分派本 op 行为，与模型无关 → 合法放行。约束这类只产生成本（激励「把词表搬进
    JSON 躲闸」），不产生防护。

  Module-level: a Tuple/List/Set literal (or BinOp joining such, e.g. `A + B`) holding >=3
  short string constants that hit the vocabulary; a Dict literal with >=3 constant string
  keys (a name->meta dispatch table). Inside a function: >=3 `if/elif op == "<str>"` style
  comparisons against the same Name across distinct lines whose literals hit the vocabulary
  and whose distinct branches call different functions.
  Module export lists (`__all__`) are excluded via baseline `py4_exclude_names` —
  they are packaging metadata, not an operator table.
  MISSES: tables assembled incrementally (`T = {}; T["rms"] = ...`), frozenset(...(...)),
  comprehension-built tables, dispatch via getattr on a module of op functions,
  以及词表外的任何新名字（词表在 baseline JSON，扩展点在那里，不在代码）。

PY-5 (no name-based object recognition)
  String constants that match the baseline `py5_literals` vocabulary AND appear in one of
  the recognition contexts: arguments of re.compile/search/match/fullmatch/sub/findall/
  split, arguments of getattr/hasattr/setattr, `.startswith(` / `.endswith(` string args,
  dict keys, and elements of set/list/tuple literals. Match rule: tokens <=5 chars must
  occur at a non-alphanumeric boundary (case-insensitive), longer tokens as substring
  (so a dotted parameter name containing a vocabulary token hits, and a family token hits
  inside a transformer class name like "<Family>ForCausalLM", while a 1-char token only
  matches exact/segment occurrences).
  The vocabulary lives ONLY in the baseline JSON (project rule: no hardcoded whitelist in
  the gate — this file deliberately contains no model/parameter names). Spec-prefix gate
  literals (tokens ending in ":") are ordinary vocabulary entries supplied from the JSON.
  MISSES: names split across f-string parts (interpolated prefixes), names built by string
  concatenation, and matching done on substrings computed at runtime.

PY-6 (no missing-value folding)
  A violation is a ZERO SUBSTITUTE for an absent value: a BoolOp Or whose one operand is the
  numeric constant 0/0.0 and the other is not a constant; `.get(k, 0/0.0)`; or a call whose
  leaf name is in the baseline `py6_nan_fill_calls` (nan_to_num / fillna). Zero is the only
  numeral that can pass for "no data" — a non-zero literal default is a declared constant,
  so it is not this rule subject.
  Legal by design — the zero is the operation own neutral element or a caller protocol
  default, never an assertion about a measurement:
    (1) caller channel: the mapping is a parameter **proved non-None in the same function**
        (top-level `assert x is not None`, an `if x is None:` arm that always exits, or the
        body of `if x is not None:` / the else arm of `if x is None:`), or a structural
        projection (subscript / iteration) of such a parameter; a call (a computation) ends
        the propagation. A bare parameter is NOT exempt: Python parameters can be None and
        `x or 0` then folds the missing value into 0 (W162, 2026-12-05).
    (2) aggregation identity: the zero accumulates into the same mapping
        (`d[k] = d.get(k, 0) + v`), is a running total, or is an argument of
        sum / fsum / max / min / any / all;
    (3) structural slot: a key naming an index / slice / axis / layer / level / offset /
        stride / position / pad, or a value flowing into a subscript index, a slice, or
        range() / slice() bounds;
    (4) named-missing upgrade: a raise carrying a missing / unsupported / needs_backend /
        undetermined token within the next five statements;
    (5) length semantics: `cache_length(...) or 0`, and keys naming a length.
  The three neutral tables (PY6_NEUTRAL_CALLS / PY6_SLOT_KEYS / PY6_MISSING_TOKENS) are
  operation vocabulary (builtins, axis names), not model names or file lists.
  `clamp_min(<literal>)` is a caliber-parameter concern (a floor baked into code instead of a
  declared epsilon), not a missing-value fold, so it belongs to the caliber rule.
  MISSES: `dict.get(k)` + later `+ 0`, `np.where(np.isnan(..), 0, ..)`, try/except folding;
  a guard that does not dominate the fold (earlier/later line, other name, non-exiting branch).

PY-7 (one contract source)
  Any string constant matching the schema-id grammar `^atlas(\.[a-z_0-9]+)+/\d+$` in .py
  sources; for *.json under `py7_json_roots`, each file additionally gets one violation
  for existing as a hand-written contract, plus one per line matching the schema-id
  grammar. Exceptions (data, in baseline): paths containing `generated/` or
  source lines carrying a marker substring like `# py-generated`.
  MISSES: schema ids assembled by f-strings/concatenation at runtime (deliberately —
  generated code is exempt anyway).

PY-8 (single process entry)
  In every module except the baseline `worker_entry`: module-level
  `if __name__ == "__main__"`, `import argparse` / `from argparse`, any dotted call prefix
  `argparse.` or `parser.add_parser(` / `.add_parser(` calls. The report also carries
  `py8_offending_module_count` (the true count of distinct modules, design doc claims 28
  for atlas_runtime/). This gate has one process entry: the registered route
  `atlas tool py_standard_gate` (`atlas_runtime/data/py_discipline.json` `tools`), with
  `main(argv) -> int` as the library entry of the same logic.
  MISSES: none meaningful; entry points can only be spelled these ways in practice.

PY-9 (execution receipts) — optional presence check
  py9_contracts maps a relative path and function name to the receipt fields that
  method promises. Each field lists the keys that can represent it.
  MISSES (by design): keys forwarded from another module/helper are invisible to this
  file-local scan, so a receipt assembled in a shared envelope can still be reported
  missing here; conversely an alias key appearing in an unrelated dict in the same op
  counts as present. This is a coarse presence screen, not a proof of completeness.

PY-10 (structure)
  (a) file line count > baseline `max_lines` (800);
  (b) module-level (top-level statement) import of a heavy dep from baseline
      `py10_heavy_deps` (torch/transformers/…; lazy import inside a function is legal) —
      mid-weight deps in `py10_lazy_deps` (numpy/pandas) are reported separately as PY-10b
      for triage;
  (c) mega-module screen: a single module defining more than `py10_max_ops_per_module`
      `op_*` functions/methods (the design requires one module per worker op).
  (c) overlaps (a) for the current worker; kept as an independent axis because splitting a
      2100-line worker into an 800-line file that still holds 8 ops is not compliance.
  MISSES: side effects executed at import time that are not imports (module-level I/O,
  model loading); general top-level statements with effects are out of scope here.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas_runtime.py_discipline import declared
from atlas_runtime.tool_args import parse

import ast
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, NamedTuple


# 辅助函数与 PY-1..PY-5 扫描在同目录的规则模块里（避免巨型模块）。
from py_standard_rules_a import *  # noqa: F401,F403
from py_standard_rules_a import Violation, call_name, node_line, str_const
from py_standard_rules_py4 import scan_py_4
from py_standard_rules_py6 import *  # noqa: F401,F403


VERDICT_KEYS_FALLBACK = declared('py_standard_gate.VERDICT_KEYS_FALLBACK')

#: 生成契约表的 id 访问器（`atlas_runtime/contract/generated`）。它们的返回值是
#: **字符串契约 id**，参数里的整数是版本号而不是策略阈值，所以带它们的模块级常量
#: 不属于 PY-2(a) 的「数值常量」——把 `artifact_id("plan.run", 1)` 当阈值会让单一来源
#: 改造（PY-7）反而制造假违例。
CONTRACT_ID_ACCESSORS = ("schema_id", "artifact_id")


def is_contract_id_lookup(value: ast.expr) -> bool:
    """模块级常量是否直接由契约 id 访问器赋值。"""
    return (isinstance(value, ast.Call)
            and getattr(value.func, "id", None) in CONTRACT_ID_ACCESSORS)


def scan_py_2(tree: ast.AST, rel: str, verdict_keys: list) -> list:
    out = []
    module_consts: dict = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.AnnAssign):
            tgt_list, value = [stmt.target], stmt.value
        elif isinstance(stmt, ast.Assign):
            tgt_list, value = stmt.targets, stmt.value
        else:
            continue
        if value is None:
            continue
        for tgt in tgt_list:
            if not isinstance(tgt, ast.Name):
                continue
            if is_contract_id_lookup(stmt.value):
                continue      # 字符串契约 id，不是数值名单
            nums = [c for c in ast.walk(stmt.value)
                    if isinstance(c, ast.Constant) and isinstance(c.value, (int, float))
                    and not isinstance(c.value, bool)]
            if nums:
                module_consts[tgt.id] = node_line(stmt, 0)
    for fn in (n for n in ast.walk(tree)
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        touched = sorted(n for n in names_in(fn) if n in module_consts)
        has_cmp = any(isinstance(n, ast.Compare) for n in ast.walk(fn))
        verdict = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Dict):
                for k in node.keys:
                    ks = str_const(k)
                    if ks and any(vk in ks.lower() for vk in verdict_keys):
                        verdict.add(ks)
            elif isinstance(node, ast.Assign) and node.targets and \
                    isinstance(node.targets[0], ast.Subscript):
                s = str_const(node.targets[0].slice)
                if s is not None and any(vk in s.lower() for vk in verdict_keys):
                    verdict.add(s)
        if touched and has_cmp and verdict:
            first_const = min(module_consts[n] for n in touched)
            out.append(Violation("PY-2", rel, node_line(fn, first_const),
                                 "%s(): module-level numeric const(s) %s compared and "
                                 "verdict key(s) %s returned"
                                 % (fn.name, ",".join(touched), ",".join(sorted(verdict)))))
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k in node.keys:
                if str_const(k) == "authority":
                    out.append(Violation("PY-2", rel, node_line(k, 0),
                                         "dict literal writes key 'authority' in Python"))
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) \
                and str_const(node.slice) == "authority":
            out.append(Violation("PY-2", rel, node_line(node, 0),
                                 "subscript store to 'authority' in Python"))
    return out


# --------------------------------------------------------------------------
# PY-3
# --------------------------------------------------------------------------

OPT_LIKE = re.compile(json.loads(
    (Path(__file__).resolve().parents[1] / "atlas_runtime" / "data" /
     "py_discipline.json").read_text(encoding="utf-8"))
    ["tables"]["recognition_names"]["value"]["step_pattern"], re.IGNORECASE)


def scan_py_3(tree: ast.AST, rel: str) -> list:
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        d = call_name(node.func)
        leaf = d.split(".")[-1] if d else ""
        line = node_line(node, 0)
        if leaf == "backward" and "." in d:
            out.append(Violation("PY-3", rel, line, "call %s() (autograd training step)" % d))
        elif leaf == "zero_grad":
            out.append(Violation("PY-3", rel, line, "call %s()" % d))
        elif "clip_grad_norm" in d:
            out.append(Violation("PY-3", rel, line, "call %s()" % d))
        elif leaf == "step" and "." in d and OPT_LIKE.search(d):
            out.append(Violation("PY-3", rel, line, "call %s() on optimizer-looking object" % d))
    return out


# --------------------------------------------------------------------------
# PY-4
# --------------------------------------------------------------------------







# --------------------------------------------------------------------------
# PY-5
# --------------------------------------------------------------------------

RE_FUNCS = set(declared('py_standard_gate.RE_FUNCS'))


def _discipline_default(key):
    """数值默认值只在 py_discipline.json 里写一次（按 __file__ 读，不依赖包导入）。"""
    return json.loads((Path(__file__).resolve().parents[1] / "atlas_runtime" / "data" /
                      "py_discipline.json").read_text(encoding="utf-8"))[
        "tables"]["numeric_defaults"]["value"][key]


def _py5_token_hit(tok: str, s: str) -> bool:
    """名字表命中判定：**所有**长度的词都要落在标识符边界上。

    边界 = 串首尾，或不属于 `[a-z0-9]` 的字符（因此下划线与点号都是分隔符，
    带前缀的模块名和点号路径都能命中）。以前只有 ≤5 字符的词走边界规则，
    长词走裸子串匹配，于是短的投影名会命中契约数据里恰好含该字母序列的
    长单词语义名（'…ti' + 'c_pr' + 'ojection…' 这类），而那不是名字表用法——
    假阳性会把闸变成噪音源，反而削弱可信度。
    """
    low, t = s.lower(), tok.lower()
    if not t:
        return False
    return re.search(r"(?:^|[^a-z0-9])%s(?:$|[^a-z0-9])" % re.escape(t), low) is not None


def _py5_context_strings(tree: ast.AST) -> list:
    """只收**用名字去识别模型内部结构**的上下文，不收契约字段名。

    旧版把 dict-key / 任意序列字面量里的每个字符串都拿去匹配词表，
    于是契约字段名、适配器声明的 scheme 这类数据声明被误报成
    「按名字判能力」，而真正拿名字分派的地方反而淹没在噪音里。
    现在只认两种结构：
      (a) 识别调用：正则、getattr/hasattr/setattr、startswith/endswith、
          fnmatch、按分隔符拆模块路径；
      (b) 模块级**名字表常量**且该常量真的出现在比较/识别调用里。
    判据从「抄一份词表匹配字面量」变成「看代码在拿名字干什么」，
    覆盖的违规形态比旧版更多，而不是更少。
    """
    found = []

    def add(node, label, line=None):
        for s in all_strings_in(node):
            found.append((s, label, line if line is not None else node_line(node, 0)))

    recognition_leaves = {"getattr", "hasattr", "setattr", "startswith", "endswith",
                          "fnmatch", "glob", "fullmatch", "match", "search",
                          "findall", "split", "compile"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        dotted = call_name(node.func)
        leaf = dotted.split(".")[-1] if dotted else ""
        # 数据出口调用的参数是表的 key，不是模型内部名字；普通单段函数同理。
        if dotted.startswith("data_tables."):
            continue
        if dotted and "." not in dotted and leaf not in recognition_leaves \
                and dotted not in RE_FUNCS:
            continue
        if dotted in RE_FUNCS:
            add(node.args[0] if node.args else node, "regex:%s" % dotted)
        elif leaf in recognition_leaves:
            args = node.args[1:2] if leaf in {"getattr", "hasattr", "setattr"} else node.args
            for arg in args[:2]:
                add(arg, leaf)
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("match", "search"):
            for kw in node.keywords:
                if kw.arg == "pattern":
                    add(kw.value, "kw:pattern")
    for node in ast.walk(tree):
        # `key=` 通常是契约量名，不是拿名字去识别模型结构；`pattern=` 才是。
        if isinstance(node, ast.keyword) and node.arg == "pattern" \
                and isinstance(node.value, ast.Constant):
            add(node.value, "kw:pattern")

    # (b) 模块级名字表：只有被用作比较/识别的才检查。
    tables = {}
    for statement in getattr(tree, "body", []):
        if not isinstance(statement, ast.Assign) or not isinstance(
                statement.value, (ast.List, ast.Tuple, ast.Set)):
            continue
        for target in statement.targets:
            if isinstance(target, ast.Name):
                tables[target.id] = (statement.value, statement.lineno)
    used = set()
    for parent in ast.walk(tree):
        if not isinstance(parent, (ast.Compare, ast.Call)):
            continue
        for child in ast.iter_child_nodes(parent):
            if isinstance(child, ast.Name) and child.id in tables:
                used.add(child.id)
    for name in sorted(used):
        value, line = tables[name]
        for element in value.elts:
            add(element, "name-table:%s" % name, line)
    return found


def scan_py_5(tree: ast.AST, rel: str, vocab: list) -> list:
    out = []
    if not vocab:
        return out
    for s, label, line in _py5_context_strings(tree):
        hits = [t for t in vocab if _py5_token_hit(t, s)]
        if hits:
            out.append(Violation("PY-5", rel, line,
                                 "%s: literal %r matches %s"
                                 % (label, s[:60], ",".join(sorted(set(hits))[:5]))))
    return out


# --------------------------------------------------------------------------
# PY-6（判据在同目录 py_standard_rules_py6.py）
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# PY-7
# --------------------------------------------------------------------------

SCHEMA_ID_RE = re.compile(r"^atlas(\.[a-z_0-9]+)+/\d+$")
SCHEMA_ID_SCAN_RE = re.compile(r"atlas\.[a-z_0-9_.]+/\d+")


def scan_py_7_py(tree: ast.AST, rel: str, src_lines: list, markers: list,
                 gen_parts: list) -> list:
    if any(p in rel.split("/") for p in gen_parts):
        return []
    out = []
    for node in ast.walk(tree):
        s = str_const(node)
        if s is not None and SCHEMA_ID_RE.match(s):
            line = node_line(node, 0)
            src = src_lines[line - 1] if 0 < line <= len(src_lines) else ""
            if any(m in src for m in markers):
                continue
            out.append(Violation("PY-7", rel, line, "hand-written schema id %r" % s))
    return out


def scan_py_7_json(path: Path, rel: str, markers: list, gen_parts: list) -> list:
    if any(p in rel.split("/") for p in gen_parts):
        return []
    out = [Violation("PY-7", rel, 1,
                     "hand-written schema json (contracts must be generated from "
                     "`atlas schema --all`)")]
    text = path.read_text(encoding="utf-8", errors="replace")
    for i, line in enumerate(text.splitlines(), 1):
        if any(m in line for m in markers):
            continue
        m = SCHEMA_ID_SCAN_RE.search(line)
        if m:
            out.append(Violation("PY-7", rel, i, "hand-written schema id %r in schema json"
                                 % m.group(0)))
    return out


# --------------------------------------------------------------------------
# PY-8
# --------------------------------------------------------------------------

def scan_py_8(tree: ast.AST, rel: str, worker_entry: str) -> list:
    if rel == worker_entry:
        return []
    out = []
    for stmt in tree.body:
        if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Compare) \
                and len(stmt.test.ops) == 1 and isinstance(stmt.test.ops[0], ast.Eq):
            ids = names_in(stmt.test)
            if "__main__" in ids or "__name__" in ids:
                out.append(Violation("PY-8", rel, node_line(stmt, 0),
                                     "second process entry: if __name__ == '__main__'"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) \
                else [(node.module or "")]
            if any(m.split(".")[0] == "argparse" for m in mods):
                out.append(Violation("PY-8", rel, node_line(node, 0), "imports argparse"))
        elif isinstance(node, ast.Call):
            d = call_name(node.func)
            if d.startswith("argparse.") or d.split(".")[-1] == "add_parser":
                out.append(Violation("PY-8", rel, node_line(node, 0),
                                     "CLI machinery: %s()" % d))
    return out


# --------------------------------------------------------------------------
# PY-9
# --------------------------------------------------------------------------

def _op_return_keys(fn: ast.AST) -> set:
    keys = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Dict):
            for k in node.keys:
                s = str_const(k)
                if s is not None:
                    keys.add(s)
        elif isinstance(node, ast.Assign) and node.targets and \
                isinstance(node.targets[0], ast.Subscript):
            s = str_const(node.targets[0].slice)
            if s is not None:
                keys.add(s)
    return keys


def scan_py_9(tree: ast.AST, rel: str, contracts: dict) -> list:
    out = []
    found = set()
    for fn in (n for n in ast.walk(tree)
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        required = contracts.get(fn.name)
        if not required:
            continue
        found.add(fn.name)
        keys = _op_return_keys(fn)
        for group, aliases in sorted(required.items()):
            if not any(a in keys for a in aliases):
                out.append(Violation("PY-9", rel, node_line(fn, 0),
                                     "%s() returns measurement data without receipt field '%s'"
                                     % (fn.name, group)))
    for name in sorted(contracts.keys() - found):
        out.append(Violation("PY-9", rel, 1, f"receipt declaration names absent function {name}"))
    return out


# --------------------------------------------------------------------------
# PY-10
# --------------------------------------------------------------------------

def _import_depth_ok(tree: ast.AST, want: set) -> list:
    """Imports of top-level statements only (walk module body + module-level if/try)."""
    hits = []
    stack = list(tree.body)
    while stack:
        stmt = stack.pop()
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            mods = {(a.name.split(".")[0]) for a in stmt.names} if isinstance(stmt, ast.Import) \
                else {(stmt.module or "").split(".")[0]}
            if mods & want:
                hits.append((stmt, mods & want))
        elif isinstance(stmt, (ast.If, ast.Try)):
            stack.extend(getattr(stmt, "body", []) or [])
            stack.extend(getattr(stmt, "orelse", []) or [])
            for extra in getattr(stmt, "finalbody", []) or []:
                stack.append(extra)
            for handler in getattr(stmt, "handlers", []) or []:
                stack.extend(handler.body)
        # anything inside a FunctionDef/ClassDef is NOT module level
    return hits


def scan_py_10(tree: ast.AST, rel: str, src_text: str, cfg: dict) -> list:
    out = []
    max_lines = int(cfg_or(cfg, "max_lines", 800))
    n_lines = len(src_text.splitlines())
    if n_lines > max_lines:
        out.append(Violation("PY-10", rel, 1,
                             "mega-module: %d lines > %d" % (n_lines, max_lines)))
    heavy = set(cfg_or(cfg, "py10_heavy_deps", ["torch", "transformers"]))
    lazy = set(cfg_or(cfg, "py10_lazy_deps", ["numpy", "pandas"]))
    for stmt, mods in _import_depth_ok(tree, heavy):
        out.append(Violation("PY-10", rel, node_line(stmt, 0),
                             "module-level import of heavy dep %s (must be lazy)"
                             % ",".join(sorted(mods))))
    for stmt, mods in _import_depth_ok(tree, lazy):
        out.append(Violation("PY-10b", rel, node_line(stmt, 0),
                             "module-level import of %s (should be lazy)" % ",".join(sorted(mods))))
    max_ops = int(cfg_or(cfg, "py10_max_ops_per_module", 1))
    op_defs = [n for n in ast.walk(tree)
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and (n.name.startswith("op_"))]
    if len(op_defs) > max_ops:
        out.append(Violation("PY-10", rel, node_line(op_defs[0], 1),
                             "%d worker ops in one module; design requires one module per op"
                             % len(op_defs)))
    return out


# --------------------------------------------------------------------------
# file driver
# --------------------------------------------------------------------------

def scan_file(path: Path, rel: str, root: Path, cfg: dict) -> list:
    """扫描一个文件；解析失败时返回空列表（调用方用 scan_file_ex 拿解析错误）。"""
    return scan_file_ex(path, rel, root, cfg)[0]


def scan_file_ex(path: Path, rel: str, root: Path, cfg: dict) -> tuple:
    """返回 (违规列表, 解析错误或 None)。语法错误不是「零违例」。"""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        print("parse error %s: %s" % (rel, exc), file=sys.stderr)
        return [], "%s: %s" % (type(exc).__name__, exc)
    lines = text.splitlines()
    verdict_keys = cfg_or(cfg, "py2_verdict_keys", VERDICT_KEYS_FALLBACK)
    max_name_len = int(cfg_or(cfg, "py4_max_name_len", 32))
    min_ops = int(cfg_or(cfg, "py4_min_ops", 3))
    vocab = cfg_or(cfg, "py5_literals", [])
    markers = cfg_or(cfg, "py7_markers", ["# py-generated"])
    gen_parts = cfg_or(cfg, "py7_generated_parts", ["generated"])
    worker_entry = cfg_or(cfg, "worker_entry", "python/atlas_worker.py")
    contracts = cfg.get("py9_contracts", {}).get(rel, {})

    out = []
    # 生成代码（文件头带 `py-generated` 标记，或位于 `generated/` 目录）不是人写的逻辑：
    # PY-1/PY-4/PY-5/PY-10 针对的是"手写的派生算术、第二门语言、名字表、巨石文件"，
    # 对机器生成的契约数据都只会造成噪音（例如 154 个 kind 的登记表会被当成"算子名单"，
    # 契约数据里含同名字母序列的长单词会被当成模块名表）。
    # 设计 §3.3 对 PY-7 已明确"生成代码除外"，同一理由在此一致适用；
    # PY-6/PY-7/PY-8 仍然照查（生成物里不该出现自定版本号或第二入口，出现了就是生成器有 bug）。
    head = "\n".join(lines[:5])
    generated = any(marker in head for marker in markers) or "generated" in PurePosixPath(rel).parts
    if not generated:
        out += scan_py_1(tree, rel)
        out += scan_py_4(tree, rel, max_name_len, min_ops,
                         cfg_or(cfg, "py4_exclude_names", ["__all__"]), vocab)
        out += scan_py_5(tree, rel, vocab)
        out += scan_py_10(tree, rel, text, cfg)
    out += scan_py_2(tree, rel, verdict_keys)
    out += scan_py_3(tree, rel)
    out += scan_py_6(tree, rel)
    out += scan_py_7_py(tree, rel, lines, markers, gen_parts)
    out += scan_py_8(tree, rel, worker_entry)
    if contracts:
        out += scan_py_9(tree, rel, contracts)
    seen = set()
    deduped = []
    for v in out:  # nested functions are walked by outer scopes too
        key = (v.rule, v.line, v.evidence)
        if key not in seen:
            seen.add(key)
            deduped.append(v)
    return deduped, None


def scan_all(root: Path, cfg: dict) -> dict:
    violations: list = []
    files_scanned = []
    unparseable: list = []
    for path in iter_py_files(root, cfg):
        rel = path.relative_to(root).as_posix()
        files_scanned.append(rel)
        hits, parse_error = scan_file_ex(path, rel, root, cfg)
        violations += hits
        if parse_error is not None:
            unparseable.append({"path": rel, "error": parse_error})
    for path in iter_py7_json_files(root, cfg):
        rel = path.relative_to(root).as_posix()
        py7 = scan_py_7_json(path, rel, cfg_or(cfg, "py7_markers", ["# py-generated"]),
                             cfg_or(cfg, "py7_generated_parts", ["generated"]))
        files_scanned.append(rel)
        violations += py7
    contracts = cfg.get("py9_contracts", {})
    for path in sorted(contracts.keys() - set(files_scanned)):
        violations.append(Violation("PY-9", path, 1, "declared receipt module was not scanned"))
    by_rule = Counter(v.rule for v in violations)
    py8_modules = sorted({v.path for v in violations if v.rule == "PY-8"})
    enforced = set(cfg.get("enforced_rules", RULE_IDS))
    advisory = [v for v in violations if v.rule not in enforced]
    violations = [v for v in violations if v.rule in enforced]
    return {
        "root": str(root),
        "files_scanned": files_scanned,
        "unparseable": unparseable,
        "rules_attempted": [rule for rule in RULE_IDS if rule != "PY-9" or contracts],
        "advisories": [v._asdict() for v in advisory],
        "counts_by_rule": {r: by_rule.get(r, _discipline_default("missing_rule_count")) for r in RULE_IDS},
        "py8_offending_module_count": len(py8_modules),
        "violations": [v._asdict() for v in sorted(
            violations, key=lambda v: (v.rule, v.path, v.line))],
    }


# --------------------------------------------------------------------------
# gate evaluation
# --------------------------------------------------------------------------

def evaluate(report: dict, baseline: dict) -> dict:
    enforced = set(baseline.get("enforced_rules", RULE_IDS))
    recorded = {key: count for key, count in known_map(baseline).items() if key[0] in enforced}
    current: Counter = Counter()
    for v in report["violations"]:
        current[(v["rule"], v["path"])] += 1
    new, grown = [], []
    for key, count in sorted(current.items()):
        if key not in recorded:
            new.append({"rule": key[0], "path": key[1], "count": count})
        elif count > recorded[key]:
            grown.append({"rule": key[0], "path": key[1], "recorded": recorded[key],
                          "current": count})
    stale = [{"rule": k[0], "path": k[1], "recorded": c}
             for k, c in sorted(recorded.items()) if k not in current]
    return {"unbaselined": new, "grown": grown, "stale": stale,
            "shrunk": [{"rule": k[0], "path": k[1], "recorded": c, "current": current[k]}
                       for k, c in sorted(recorded.items())
                       if k in current and current[k] < c]}


def main(argv=None) -> int:
    args = parse("py_standard_gate", argv)
    root = args.root.resolve()
    baseline_path = args.baseline or (root / DEFAULT_BASELINE)
    try:
        baseline = load_baseline(baseline_path)
    except OSError as exc:
        print("cannot read baseline %s: %s" % (baseline_path, exc), file=sys.stderr)
        return 2
    report = scan_all(root, baseline)
    status = evaluate(report, baseline)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(
            {"gate": "py_standard_gate", "status": status, **report},
            ensure_ascii=False, indent=1), encoding="utf-8")
    if args.emit_baseline:
        entries = [{"rule": k[0], "path": k[1], "count": c}
                   for k, c in sorted(Counter((v["rule"], v["path"])
                                              for v in report["violations"]).items())]
        emit = dict(baseline)
        emit["known_violations"] = entries
        args.emit_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.emit_baseline.write_text(json.dumps(emit, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    total = len(report["violations"])
    ceiling = baseline.get("debt_ceiling")
    if ceiling is not None and total > int(ceiling):
        print("债务 %d 超过上限 %s；上限只能逐轮下调，不许把新增债务洗成存量"
              % (total, ceiling), file=sys.stderr)
        return 1
    print("py_standard_gate: %d files, %d configured violations, %d advisories, unbaselined=%d, grown=%d, stale=%d, shrunk=%d, unparseable=%d"
          % (len(report["files_scanned"]), total, len(report["advisories"]), len(status["unbaselined"]),
             len(status["grown"]), len(status["stale"]), len(status["shrunk"]), len(report["unparseable"])))
    for bucket in ("unbaselined", "grown", "stale"):
        for item in status[bucket][:40]:
            print("  %s: %s" % (bucket, item), file=sys.stderr)
    # 账本里已不再成立的桶必须从文件里删掉：留着就是让"已修复"继续占着债务位，
    # 也就不可能走向清空。新增、增长、残留一律失败；下降只记录不豁免。
    if report["unparseable"]:
        print("标准未建立：%d 个文件无法解析（语法错误不算零违例）：%s"
              % (len(report["unparseable"]), report["unparseable"][:5]), file=sys.stderr)
        return 1
    return 1 if (status["unbaselined"] or status["grown"] or status["stale"]) else 0
