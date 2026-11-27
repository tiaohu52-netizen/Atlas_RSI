#!/usr/bin/env python3
"""region-stats 后端实现：按 RegionUnit 读一个 safetensors 切片的 **L1 值**，统计量交给 Rust。

**它不是进程入口**（PY-8）：唯一入口是 ``python/atlas_worker.py``；``atlas backend run``
按 manifest 的 ``transport.command`` 起 worker，worker 再按本模块声明的 quantity 调到这里。

**算术只有一份**（PY-1 / 设计 §1.2）：本模块只做「按 region_unit 读到什么字节」——
切片、形状、dtype、元素数是 L1；norm / mean / dot / cos / 投影残差长度是 L2，
一律**点名公式**交给唯一的 ``atlas`` 二进制求值（``atlas_runtime/ir_eval.py``）。
所以这里没有 ``np.linalg.norm``、没有除法、没有跨行均值。

缺失是缺失，不是 0（PY-6）：读不到张量、region 越界、形状不一致、二元算子缺第二个
region ⇒ 如实 ``error``，不返回读数。
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

#: 一个算子的实现 = 一串 IR 公式步骤；前一步的输出用 ``PREV`` 传给下一步。
PREV = "<prev>"

#: 请求参数名（PROTOCOL §5 / manifest 的 required_parameters）。
REGION_PARAM = "region_unit"
OTHER_REGION_PARAM = "other_region_unit"
OPERATION_PARAM = "operation"

#: region 里读到的数是**权重原始值**：读数单位由请求说话，默认按无量纲标量记账。
READ_UNIT = "scalar"

#: 算子实现放在这个前缀下（命名约定）⇒ 函数与入口都没有算子名单（PY-4）。
OPERATION_PREFIX = "operation_"

#: 值要内联进 IR 文档才有求值入口；超过这个元素数就不算（不降级回 Python 自己算）。
MAX_INLINE_ELEMENTS = int(os.environ.get("ATLAS_BACKEND_MAX_INLINE_ELEMENTS", "200000"))


class RegionProblem(ValueError):
    """请求给不出一个可读的 region；不补默认值，不猜形状。"""


@dataclass(frozen=True)
class RegionOperation:
    """一条 region 算子：自己的名字、需要几个 region、它的公式步骤。"""
    name: str
    regions: int
    steps: Callable[..., List[Tuple[str, Sequence[Tuple[str, Any, str]]]]]


def _numpy():
    import numpy as np

    return np


def _load_tensors(path: Path) -> Dict[str, Any]:
    from safetensors.numpy import load_file

    return load_file(str(path))


# --------------------------------------------------------------------------- L1 读取
def _region_of(value: Any, label: str) -> Dict[str, Any]:
    """``region_unit`` ⇒ {unit, module, lo, hi}；缺项就点名，不补默认。"""
    if isinstance(value, str):
        with open(value, encoding="utf-8") as handle:
            value = json.load(handle)
    if not isinstance(value, dict):
        raise RegionProblem("params.%s 必须是对象或 JSON 文件路径" % label)
    module = str(value.get("module") or "")
    dim = value.get("dim")
    if not module or not isinstance(dim, list) or len(dim) != 2:
        raise RegionProblem("%s 缺 module 或 dim=[lo,hi]" % label)
    lo, hi = int(dim[0]), int(dim[1])
    if lo < 0 or lo >= hi:
        raise RegionProblem("%s 的 dim 必须满足 0 <= lo < hi" % label)
    return {"unit": value, "module": module, "lo": lo, "hi": hi}


def read_region(tensors: Dict[str, Any], region: Dict[str, Any]) -> Tuple[List[float], Dict[str, Any]]:
    """按 region_unit 读一个切片的**原始值**（展平成一行）＋ L1 事实。"""
    np = _numpy()
    module = region["module"]
    if module not in tensors:
        known = sorted(tensors)[:20]
        raise RegionProblem("tensor key 不存在：%s（本文件前 %d 个键：%s）"
                            % (module, len(known), ", ".join(known)))
    tensor = np.asarray(tensors[module])
    if tensor.ndim == 0:
        raise RegionProblem("region 不能作用于标量张量")
    width = tensor.shape[-1]
    lo, hi = region["lo"], region["hi"]
    if hi > width:
        raise RegionProblem("region [%d:%d] 越界（最后一维 %d）" % (lo, hi, width))
    sliced = tensor[..., lo:hi]
    values = [float(v) for v in sliced.astype(np.float64).reshape(-1).tolist()]
    facts = {"module": module, "dim": [lo, hi], "shape": [int(v) for v in sliced.shape],
             "numel": len(values), "dtype": str(tensor.dtype)}
    return values, facts


# --------------------------------------------------------------------------- 算子（点名公式）
def operation_norm(values: List[float]):
    """‖region‖ ⇒ 公式 `slice_norm`（Rust 求值）。"""
    return [("slice_norm", [("x", values, READ_UNIT)])]


def operation_mean(values: List[float]):
    """region 元素的均值 ⇒ 公式 `estimator_mean`。"""
    return [("estimator_mean", [("x", values, READ_UNIT)])]


def operation_dot(values: List[float], other: List[float]):
    """两个 region 的内积 ⇒ 公式 `slice_dot`。"""
    return [("slice_dot", [("x", values, READ_UNIT), ("y", other, READ_UNIT)])]


def operation_cos(values: List[float], other: List[float]):
    """两个 region 的余弦 ⇒ 公式 `slice_cos`。"""
    return [("slice_cos", [("x", values, READ_UNIT), ("y", other, READ_UNIT)])]


def operation_proj_norm(values: List[float], other: List[float]):
    """到另一个 region 方向的正交残差长度 ⇒ `slice_residual` 再 `slice_norm`。"""
    return [("slice_residual", [("x", values, READ_UNIT), ("d", other, READ_UNIT)]),
            ("slice_norm", [("x", PREV, READ_UNIT)])]


def operations() -> List[RegionOperation]:
    """本后端实现的算子登记（在函数里构造：模块级字符串名单会被读成算子名单，PY-4）。

    名字来自函数名（命名约定），**需要几个 region 由这条实现的形参个数声明**：
    二元算子缺第二个 region 就是请求的问题，不是这里的默认值（PY-6 不补第二个 region）。
    """
    module = sys.modules[__name__]
    out: List[RegionOperation] = []
    for attribute in sorted(dir(module)):
        if not attribute.startswith(OPERATION_PREFIX):
            continue
        implementation = getattr(module, attribute)
        if not callable(implementation):
            continue
        arity = implementation.__code__.co_argcount
        out.append(RegionOperation(name=attribute[len(OPERATION_PREFIX):],
                                   regions=arity,          # 形参个数 = 需要几个 region
                                   steps=implementation))
    return out


def _steps_of(read: Dict[str, Any]):
    """按这条实现的元数喂参数（一元只给 values，二元再给第二个 region）。"""
    args = [read["values"], read["other_values"]]
    return read["operation"].steps(*args[:read["operation"].regions])


def find_operation(name: str) -> RegionOperation:
    """按声明的名字找实现；没有 ⇒ None（调用方据此回 needs_backend，不猜、不算 0）。"""
    for item in operations():
        if item.name == name:
            return item
    return None


# --------------------------------------------------------------------------- 请求 ⇒ L1
def params_of(request: Dict[str, Any]) -> Dict[str, Any]:
    return request.get("params") or {}


def read_request(request: Dict[str, Any], operation: RegionOperation) -> Dict[str, Any]:
    """请求 ⇒ {operation, values, other_values, facts, region, other_region}；只读，不算。"""
    params = request.get("params") or {}
    region = _region_of(params.get(REGION_PARAM), REGION_PARAM)
    uri = (request.get("model") or {}).get("uri")
    if not uri:
        raise RegionProblem("request.model.uri 必须指向 safetensors 文件")
    path = Path(str(uri))
    if not path.exists():
        raise RegionProblem("safetensors 文件不存在：%s" % path)
    try:
        tensors = _load_tensors(path)
    except RegionProblem:
        raise
    except Exception as exc:
        raise RegionProblem("读取 safetensors 失败：%s" % exc) from exc
    values, facts = read_region(tensors, region)
    if facts["numel"] > MAX_INLINE_ELEMENTS:
        raise RegionProblem("region 有 %d 个元素，超过能内联进 IR 文档的上限 %d；"
                            "缺的组件是「计算输入按地址物化」（atlas.computation/2 的张量引用"
                            "还没有求值侧），不是本后端的实现便利"
                            % (facts["numel"], MAX_INLINE_ELEMENTS))
    out: Dict[str, Any] = {"operation": operation, "values": values, "facts": facts,
                           "region": region["unit"], "other_values": [],
                           "other_region": None, "other_facts": {}}
    if operation.regions > 1:
        raw_other = params.get(OTHER_REGION_PARAM)
        if raw_other is None:
            raise RegionProblem("operation=%s 需要 params.%s"
                                % (operation.name, OTHER_REGION_PARAM))
        other = _region_of(raw_other, OTHER_REGION_PARAM)
        other_values, other_facts = read_region(tensors, other)
        if other_facts["shape"] != facts["shape"]:
            raise RegionProblem("两个 region 形状不同：%s vs %s"
                                % (facts["shape"], other_facts["shape"]))
        out.update({"other_values": other_values, "other_region": other["unit"],
                    "other_facts": other_facts})
    return out


# --------------------------------------------------------------------------- IR 求值
def output_unit(formula: str, read_unit: str) -> str:
    """公式声明的返回单位 ⇒ IR 身份里要写的那个单位（单位表来自 CLI，不在这里抄）。

    `u` / `u[]` / `u*v` 这类带单位变量的返回跟着实参的单位走；
    `cosine` / `share` 这种具名单位就是它自己。缺的组件：IR 侧还没有把 `u*v`
    化简成具体乘积单位的通道，所以带变量的返回一律按**基单位**记账。
    """
    from atlas_runtime import ir_eval

    declared = ir_eval.formula_signatures()[formula]["ret"]
    base = declared.replace("[]", "").split("*")[0].split("^")[0]
    if base in ("u", "v"):
        return read_unit
    return declared.replace("[]", "")


def evaluate_chain(steps: List[Tuple[str, Sequence[Tuple[str, Any, str]]]], read_unit: str) -> Tuple[float, str]:
    """把 L1 值接进 IR 公式，由唯一的 ``atlas`` 求值；Python 一侧一个算式都没有（PY-1）。"""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if root not in sys.path:
        sys.path.insert(0, root)
    from atlas_runtime import ir_eval

    carried = None
    value = None
    last = ""
    unit = read_unit
    for formula, args in steps:
        bound = [(port, (carried if want is PREV else want), given)
                 for port, want, given in args]
        unit = output_unit(formula, read_unit)
        value = ir_eval.evaluate(formula, bound, out_unit=unit)
        carried = value
        last = formula
    if isinstance(value, (list, tuple)):
        raise ir_eval.IrEvalError("公式 `%s` 的链末不是标量读数，收到数组" % last)
    return float(value), unit


def tensor_region_stats(request: Dict[str, Any]) -> Dict[str, Any]:
    """quantity ``tensor.region_stats``：读 L1 region ⇒ 点名公式 ⇒ 交 Rust 求值。"""
    name = str(params_of(request).get(OPERATION_PARAM) or "norm")
    operation = find_operation(name)
    if operation is None:
        # 没有这条算子是**缺实现**，不是算成 0，也不是请求格式错（PROTOCOL §5 的状态语义）。
        return {"status": "needs_backend",
                "reason": "本后端没有 region 算子 %r（已实现：%s）"
                          % (name, ", ".join(sorted(item.name for item in operations())))}
    try:
        read = read_request(request, operation)
    except RegionProblem as exc:
        return {"status": "error", "reason": str(exc)}
    want_unit = str(request.get("unit") or "")
    read_unit = READ_UNIT
    steps = _steps_of(read)
    try:
        value, unit = evaluate_chain(steps, read_unit)
    except Exception as exc:
        # 公式不可用 / 求值入口起不来 / 元素数超上限：都是「没有成立」，不是 0，
        # 也不因为求值器不可用就退回 Python 自己算（那会把 PY-1 再欠一遍）。
        return {"status": "error", "reason": "%s: %s" % (type(exc).__name__, exc)}
    if want_unit and want_unit != unit:
        # 单位是可比性身份：不一致就点名，不静默把 cosine 改写成 scalar 交出去。
        return {"status": "error",
                "reason": "算子 %s 的读数单位是 `%s`（公式声明），请求要的是 `%s`；"
                          "请改请求的 unit —— 没有具名换算公式之前不自己换算"
                          % (read["operation"].name, unit, want_unit),
                "meta": {"formula_unit": unit, "requested_unit": want_unit}}
    if not math.isfinite(value):
        return {"status": "error",
                "reason": "region 统计量非有限（基向量长度 0 ⇒ cos/投影未定义）",
                "meta": {"region_unit": read["region"], "operation": read["operation"].name}}
    meta: Dict[str, Any] = {
        "region_unit": read["region"],
        "operation": read["operation"].name,
        "computation": [{"formula": formula, "operands": len(args)} for formula, args in steps],
        "evaluator": "atlas compute run via atlas_runtime.ir_eval",
        "read_unit": read_unit,
        "level": "l2_from_rust_formulas",
        "needs_formula": {"std": "region 标准差没有分发公式（slice_stack_variance 只给按列方差）"},
    }
    meta.update(read["facts"])
    if read["other_region"] is not None:
        meta[OTHER_REGION_PARAM] = read["other_region"]
        meta.update(read["other_facts"])
    return {"status": "ok", "value": value, "unit": unit, "meta": meta}


#: 量名 ⇒ 实现；由实现自己声明（入口没有量名表，PY-4）。
#: 与 manifest（``backends/region-stats.json``）的 capabilities 一一对应。
CAPABILITIES = (
    ("tensor.region_stats", tensor_region_stats),
)


def declare(handlers) -> None:
    """把本后端实现的量登记进 worker 的能力注册表。"""
    for quantity, implementation in CAPABILITIES:
        handlers.register(quantity, implementation, source="region-stats")
