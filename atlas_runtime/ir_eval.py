"""用 Atlas 原生公式目录中的具名公式计算带单位的读数。

本模块把实参写入 atlas.computation/2 计算文档，通过 atlas compute run 取得结果。
公式定义位于 crates/atlas-formula/formulas/。调用错误通过 IrEvalError 保留原生诊断。"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import ir_doc
from .contract.generated import SCHEMA_IDS
from .paths import native_executable

#: 唯一语言里的计算包 schema id（由 Rust 注册表生成，不在这里抄字面量）。
COMPUTATION_SCHEMA = SCHEMA_IDS["computation"]

#: 求值用的二进制；与 worker/CLI 保持同一个入口（PY-8：不存在第二个入口）。
ATLAS_BIN = native_executable()


class IrEvalError(RuntimeError):
    """IR 求值没有成立；携带 CLI 的原始说明，让调用方能看清缺什么。"""


def formula_signatures() -> Dict[str, Dict[str, Any]]:
    """公式库里每条公式的**签名**：名字 ⇒ （形参类型串按顺序、产出单位）。

    只从 CLI 的 `--json` 取，不在 Python 抄一份名单或单位表；产出单位是公式声明的一部分，
    调用方要按它写输出端口的身份（`graph.unit_equality` 按标签核对，不做隐式换算）。
    """
    try:
        proc = subprocess.run([ATLAS_BIN, "formula", "list", "--json"],
                              capture_output=True, text=True)
    except OSError as exc:
        raise IrEvalError("求值入口 `%s` 起不来：%s" % (ATLAS_BIN, exc)) from exc
    if proc.returncode != 0:
        raise IrEvalError("`atlas formula list --json` 失败：%s" % (proc.stderr or proc.stdout).strip())
    try:
        entries = json.loads(proc.stdout)["formulas"]
        return {str(entry["name"]): {
            "params": list(entry["params"]),
            "ret": str(entry["ret"]),
            "param_forms": list(entry.get("param_forms") or []),
            "ret_form": entry.get("ret_form"),
            "digest": str(entry.get("digest") or ""),
        } for entry in entries}
    except (ValueError, KeyError, TypeError) as exc:
        raise IrEvalError("`atlas formula list --json` 的输出不成形：%s" % exc) from exc


def formula_names() -> List[str]:
    """当前公式库里的**名字**（来自 CLI，不在这抄一份名单）。"""
    return sorted(formula_signatures())


def resolve_output_unit(formula: str, args: Sequence[Tuple[str, Any, str]]) -> str:
    """按公式声明的形参单位绑定，推出输出单位。

    * 形参是单位变量（`u[]`）⇒ 绑到该实参声明的单位；同名变量必须一致，
      冲突就是冲突，不替调用方挑一个。
    * 产出是具名单位（`-> nat` / `-> probability`）⇒ 原样返回。
    * 产出是单位表达式（`-> u*v`）⇒ 没有唯一答案，要求显式 `out_unit`。
    """
    signatures = formula_signatures()
    if formula not in signatures:
        raise IrEvalError("公式 %r 不在公式库里；不能从签名推输出单位" % formula)
    sig = signatures[formula]
    forms = sig["param_forms"]
    if len(args) != len(forms):
        raise IrEvalError("公式 %s 有 %d 个形参，收到 %d 个实参"
                          % (formula, len(forms), len(args)))
    bindings: Dict[str, str] = {}
    for form, (_name, _value, unit) in zip(forms, args):
        if str(form.get("kind")) != "var":
            continue
        var = str(form.get("name"))
        if var in bindings and bindings[var] != unit:
            raise IrEvalError("单位变量 %s 绑定了多个不同单位：%s 与 %s"
                              % (var, bindings[var], unit))
        bindings[var] = str(unit)
    ret_form = sig.get("ret_form") or {}
    kind = str(ret_form.get("kind") or "")
    if kind == "expr":
        raise IrEvalError("公式 %s 的产出单位是单位表达式 `%s`，没有唯一答案；"
                          "请显式传 out_unit" % (formula, sig["ret"]))
    if kind == "named":
        return sig["ret"]
    var = str(ret_form.get("name"))
    if kind != "var" or var not in bindings:
        raise IrEvalError("公式 %s 的返回单位 `%s` 没有可绑定的结构化形式；请显式传 out_unit"
                          % (formula, sig["ret"]))
    return bindings[var]


def evaluate(formula: str, args: Sequence[Tuple[str, Any, str]], out_unit: Optional[str] = None,
             estimator: str = "", quantity: str = "value",
             keep_doc: Optional[str] = None,
             formula_sources: Sequence[str] = ()) -> Any:
    """按 IR 公式求值一个量。

    `args` 是 `[(参数名, 读数, 单位)]`，顺序与公式声明一致；**参数名必须与公式的形参名
    相同**——那现在是图闸 `graph.arg_ports` 硬核对的（`crates/atlas-compute/src/graph.rs`）：
    端口名写成别的、或把两个操作数的顺序与名字配错，`compute check`/`compute run` 直接拒。
    这条在 2026-11-02 之前并不成立（`port: "banana"` 曾经照样通过），所以老 IR 文档如果
    带着不匹配的端口名会在检查期被点名，而不是静默算成另一个量。`estimator` 留空时写成
    `ir.<formula>`，让读数能指回它用的是哪条公式（身份仍可追溯）。

    `formula_sources` 是**随包携带的 `.atlas` 公式源**（正式字段 `local_formulas`）：
    不用先注册、不用重编译，Rust 在求值前现编译并做语法 / 单位 / 类型 / 元数检查。
    Python 在这里只交出表达式文本，一个算式都不写（PY-1）；不传就保持原行为，
    未注册的公式名仍然报错，不会凭空算出来。
    """
    names = {arg[0] for arg in args}
    if len(names) != len(args):
        raise IrEvalError("参数名重复：%s" % sorted(names))
    if out_unit is None:
        out_unit = resolve_output_unit(formula, args)
    # 组织交给唯一组织者：这里只描述「算什么」，不拼契约字段、不自己起进程。
    doc = ir_doc.Document("ir-eval-%s" % formula, local_formulas=formula_sources)
    for name, value, unit in args:
        doc.add_input(ir_doc.input_value(name, value, unit=unit))
    doc.add_node(ir_doc.node("m", formula, [(name, name) for name, _v, _u in args],
                             out_unit=out_unit,
                             estimator=estimator or "ir.%s" % formula))
    doc.add_output(ir_doc.output_value("out", "m", quantity))
    # 传本模块的 ATLAS_BIN：它可被测试替换，用来钉住「缺二进制必须大声失败」。
    result = doc.run(keep=keep_doc, error_cls=IrEvalError, binary=ATLAS_BIN)
    return ir_doc.read_output(result, "out", error_cls=IrEvalError)


def batch_values(formula: str, args_per_row: Sequence[Sequence[Tuple[str, Any, str]]],
                 out_unit: Optional[str] = None, **kw) -> List[float]:
    """逐行求值（每条 IR 只做算术，不做循环）；任何一行不过就整体失败。"""
    return [float(evaluate(formula, args, out_unit=out_unit, **kw)) for args in args_per_row]


# --------------------------------------------------------------------- 常用 L2 便捷入口
# 这些不是「第二门语言」：它们只是把常见的 L2 形态（比、均值、求和）点名给公式库，
# 调用点因此不在 Python 里写算术（PY-1）。名字带 `_of` 后缀，避免与内核词表重名。

def ratio_of(x, y, unit: str) -> float:
    """两个同单位量的比（L2，交公式库 ``ratio``）。"""
    return float(evaluate("ratio", [("x", x, unit), ("y", y, unit)], out_unit="ratio"))


def mean_of(values, unit: str) -> float:
    """数组均值（L2，交公式库 ``estimator_mean``）。"""
    return float(evaluate("estimator_mean", [("x", list(values), unit)], out_unit=unit))


def sum_of(values, unit: str) -> float:
    """数组求和（L2，交公式库 ``estimator_sum``）。"""
    return float(evaluate("estimator_sum", [("x", list(values), unit)], out_unit=unit))
