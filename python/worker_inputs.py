"""worker_inputs -- 请求 ⇒ 执行器入参的适配（token 行、测量计划、改写臂）。

**为什么单独一个模块**：这一段是所有测量类 op 的共同前置（协议 §1.1 的请求形状），
放在入口里会把巨石文件撑大（PY-10），放进某个 op 里又会被复制成两份。

这里只做**校验与搬运**：不补默认值（PY-6 —— 「没给」与「给 0」是两件事），
不猜 token、不猜层号、不给缺失的计划项编算法。
契约 id 一律来自生成的登记表（PY-7）。
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from worker_protocol import digest_json, schema_id


def same_execution_device(left: str, right: str) -> bool:
    """An unindexed CUDA device denotes the active device of this worker."""
    if left == right:
        return True
    if "cuda" not in (left, right):
        return False
    indexed = right if left == "cuda" else left
    if not indexed.startswith("cuda:"):
        return False
    import torch
    return torch.device(indexed).index == torch.cuda.current_device()


def batch_sample_identity(batch: Any, index: int) -> Dict[str, Any]:
    """Record the exact batch facets, including the scoring mask and targets."""
    def values(tensor: Any) -> Any:
        return None if tensor is None else tensor.detach().cpu().reshape(-1).tolist()

    facets = {"input_ids": values(batch.input_ids), "target_ids": values(batch.target_ids),
              "positions": values(batch.positions), "seg_ids": values(batch.seg_ids),
              "seg_names": list(batch.seg_names)}
    return {"index": index,
            "token_sha256": digest_json(values(batch.input_ids)),
            "batch_sha256": digest_json(facets)}


def int_ids(value: Any, where: str) -> List[int]:
    """把 token id 数组校验成 int 列表（布尔、字符串、浮点一律拒绝：不猜）。"""
    if not isinstance(value, (list, tuple)):
        raise ValueError("%s 必须是整数数组" % where)
    out: List[int] = []
    for v in value:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("%s 里有非整数 %r（token id 不猜）" % (where, v))
        out.append(int(v))
    if not out:
        raise ValueError("%s 是空的" % where)
    return out


def finite_number(value: Any, where: str) -> float:
    """协议数值必须是有限 real；不把 NaN/Inf 传给下游。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s 必须是有限数值" % where)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("%s 必须是有限数值" % where)
    return number


def event_status(row: Dict[str, Any], where: str) -> None:
    """Validate event shape without inventing status or unit."""
    status = row.get("status")
    if not isinstance(status, str) or not status:
        raise ValueError("%s 缺 status（malformed event 不得默认为 ok）" % where)
    if status == "ok":
        if "value" not in row or not isinstance(row.get("unit"), str) or not row["unit"]:
            raise ValueError("%s 的 ok 事件必须同时有 value 和 unit" % where)
        value = row["value"]
        if isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                finite_number(item, "%s.value[%d]" % (where, i))
        else:
            finite_number(value, "%s.value" % where)
    elif "value" in row:
        raise ValueError("%s 的非 ok 事件不得带 value" % where)


def measure_rows_from_ids(raw: Any) -> List[List[int]]:
    """``input_ids`` ⇒ 多行 token id；``[1,2]`` 是一行，``[[1,2],[3]]`` 是多行。"""
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("input_ids 必须是非空的整数数组（或数组的数组）")
    first = raw[0]
    if isinstance(first, (list, tuple)):
        return [int_ids(r, "input_ids[%d]" % i) for i, r in enumerate(raw)]
    return [int_ids(raw, "input_ids")]


def optional_int(value: Any, where: str) -> Optional[int]:
    """「没给」保持 None，不折叠成 0（PY-6）；给了就必须是整数。"""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("%s 必须是整数或省略，收到 %r" % (where, value))
    return int(value)


def cut_ids(ids: List[int], cut: Optional[int]) -> List[int]:
    if cut is not None and cut > 0:
        ids = ids[:cut]
    if not ids:
        raise ValueError("cut=%r 把这一行截空了（测量不补 token）" % (cut,))
    return ids


def layer_index(pid: str) -> int:
    """从通路 id 里读层号（读不到就排最后），只为让轴标签稳定可复算。"""
    parts = str(pid).split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                return 1 << 30
    return 1 << 30


# --------------------------------------------------------------------------- 声明式入参
def required_text(payload: Dict[str, Any], key: str, why: str) -> str:
    """必须显式给出的字符串入参：缺了或空白就点名拒绝（PY-6：不补默认值）。"""
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("%s 必须显式给出（%s）；本操作不回落任何本机默认路径或默认值" % (key, why))
    return value.strip()


def required_list(payload: Dict[str, Any], key: str, why: str) -> List[Any]:
    """必须显式给出的非空数组入参。"""
    value = payload.get(key)
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("%s 必须显式给出非空数组（%s）" % (key, why))
    return list(value)


def required_int(payload: Dict[str, Any], key: str, why: str) -> int:
    """必须显式给出的整数入参（布尔、浮点、字符串一律拒绝：不猜）。"""
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("%s 必须显式给出整数（%s），收到 %r" % (key, why, value))
    return int(value)


def required_number(payload: Dict[str, Any], key: str, why: str) -> float:
    """必须显式给出的有限数值入参。"""
    value = payload.get(key)
    if value is None:
        raise ValueError("%s 必须显式给出有限数值（%s）" % (key, why))
    return finite_number(value, key)


def required_device(payload: Dict[str, Any], key: str = "device") -> str:
    """执行设备必须由请求点名：不猜 cuda，也不把 cpu 悄悄当成 cuda。"""
    device = required_text(payload, key, "cpu / cuda / cuda:N")
    if device != "cpu" and not device.startswith("cuda"):
        raise ValueError("%s=%r 不是可执行设备名（cpu / cuda / cuda:N）" % (key, device))
    if device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise ValueError("%s=%s 不可用：torch 报告本进程没有 CUDA 设备" % (key, device))
    return device

# --------------------------------------------------------------------------- op=measure 计划
def load_measure_plan(req: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """从请求里取测量计划 ⇒ (计划项, 被预算截掉的项, 来源说明)。

    ``plan`` 收三种形状：路径 / 内联计划对象 / 计划项数组；``plan_item`` 也收。
    **只做「取出 items」**：不重排、不补字段、不替计划编口径。
    """
    plan_schema = schema_id("observation_plan")
    raw = req.get("plan")
    source = "plan"
    if raw is None:
        raw = req.get("plan_item")
        source = "plan_item"
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise ValueError("op=measure 必须给 plan（%s 的路径、计划对象或计划项数组）" % plan_schema)

    dropped: List[Any] = []
    inline = True
    if isinstance(raw, str):
        path = raw.strip()
        if not os.path.exists(path):
            raise ValueError("测量计划文件不存在：%s" % path)
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        source = path
        inline = False
    if isinstance(raw, dict):
        declared = str(raw.get("schema") or "")
        if declared and declared != plan_schema:
            raise ValueError("plan.schema 是 %r，不是 %s" % (declared, plan_schema))
        if isinstance(raw.get("items"), list):
            items = raw["items"]
            dropped = raw.get("dropped") or []
        elif "quantity" in raw:
            items = [raw]
        else:
            raise ValueError("plan 里没有 items 数组（%s 的 items 必填）" % plan_schema)
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("plan 必须是路径、计划对象或计划项数组")

    if inline:
        source = "plan_item(inline)" if source == "plan_item" else "plan(inline)"
    if not isinstance(dropped, list):
        raise ValueError("plan.dropped 必须是数组")
    if not items:
        raise ValueError("测量计划是空的（items 为空）：空计划不产出空数组")
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError("plan.items[%d] 必须是对象" % i)
        if not str(item.get("quantity") or "").strip():
            raise ValueError("plan.items[%d] 缺 quantity（量名不猜）" % i)
    return list(items), [d for d in dropped if isinstance(d, dict)], str(source)


#: 计划项没写 estimator 时的口径名。**不是模型专属的名字**，只说「执行器读的」。
MEASURE_DEFAULT_ESTIMATOR = "atlas_runtime.measure"


def measure_qty_meta(items: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    """每个量唯一的读数口径（computes / estimator / scope / unit）。

    **口径不一致就拒绝**：bundle 的 key 是量名；同一个 key 混两套口径，
    下游判据会把不可比的两个数当成同一个量。宁可报错，也不合并。
    """
    out: Dict[str, Dict[str, str]] = {}
    for item in items:
        qty = str(item.get("quantity") or "")
        meta = {
            "computes": str(item.get("computes") or ""),
            "estimator": str(item.get("estimator") or MEASURE_DEFAULT_ESTIMATOR),
            "scope": str(item.get("scope") or "n/a"),
            "unit": str(item.get("unit") or "scalar"),
        }
        prev = out.get(qty)
        if prev is not None and prev != meta:
            raise ValueError("量 %r 在计划里有多个口径（%s / %s）；同一 key 不能混口径，请拆开计划"
                             % (qty, prev, meta))
        out[qty] = meta
    return out


# --------------------------------------------------------------------------- 改写臂
def arm_keys() -> Tuple[str, ...]:
    """``op=intervene`` 一条臂允许的键；之外的键一律拒绝（不猜调用方想表达什么）。

    在函数里构造：模块级的字符串元组会被读成算子名单（PY-4）。
    """
    return ("id", "module", "primitive", "slice", "where", "scale", "seed")


def reject_unsupported_primitives(req: Dict[str, Any]) -> None:
    if "primitives" in req:
        primitives = req["primitives"]
        if not isinstance(primitives, list):
            raise ValueError("primitives 必须是数组")
        if primitives:
            raise NotImplementedError("这条 op 不执行 primitives；带着未执行的臂回读数就是伪造改写结果")


def arm_label(spec: Dict[str, Any]) -> str:
    """臂标签 = **请求自己说的东西**（模块名 + 原语 + 切片），worker 不发明层号。"""
    from atlas_runtime import intervention as IV

    lo, hi = IV._specific_slice(spec)
    label = "%s:%s[%d:%d]" % (spec["module"], spec["primitive"], lo, hi)
    if spec["primitive"] == "scale" and "scale" in spec:
        label += ":s=%r" % (float(spec["scale"]),)
    if "seed" in spec:
        label += ":seed=%d" % int(spec["seed"])
    return label


def intervention_arms(req: Dict[str, Any]) -> List[Dict[str, Any]]:
    """把 ``primitives`` 校验成臂表：基线在第一位，其余按请求顺序（协议 §1.1）。

    这里只做**形状**校验。模块在不在这个模型上是后验问题（要拿到模型才知道），
    留到执行阶段逐臂报 missing —— 但绝不把基线读数抄给一条取不到模块的臂。
    """
    from atlas_runtime import intervention as IV
    from atlas_runtime.worker_probe import BASELINE_ARM

    raw = req.get("primitives")
    if raw is None:
        raise ValueError("op=intervene 需要 primitives 数组（协议 §1.1）：没有臂就不是干预")
    if not isinstance(raw, list):
        raise ValueError("op=intervene 需要 primitives 数组，收到 %r" % (type(raw).__name__,))
    if not raw:
        raise ValueError("op=intervene 的 primitives 不能为空数组：那是『不干预』，请走 op=probe")

    allowed = set(arm_keys())
    arms: List[Dict[str, Any]] = [{"id": BASELINE_ARM, "spec": None, "label": BASELINE_ARM}]
    seen = {BASELINE_ARM}
    for index, item in enumerate(raw):
        at = "primitives[%d]" % index
        if not isinstance(item, dict):
            raise ValueError("%s 必须是对象（module / primitive / slice / where …），收到 %r"
                             % (at, type(item).__name__,))
        unknown = sorted(set(item) - allowed)
        if unknown:
            raise ValueError("%s 有未知键 %s（协议 §1.1 只认 %s）"
                             % (at, ", ".join(unknown), ", ".join(sorted(allowed))))
        module = item.get("module")
        if not isinstance(module, str) or not module.strip():
            raise ValueError("%s.module 必须是非空字符串（模块名来自请求或模型声明，worker 不硬编码）" % at)
        primitive = item.get("primitive")
        if primitive not in IV.PRIMITIVES:
            raise ValueError("%s.primitive %r 不在原语表（允许：%s）"
                             % (at, primitive, ", ".join(IV.PRIMITIVES)))
        IV._specific_slice(item)          # 切片形状与合法性
        IV._where(item)                   # input / output
        if "scale" in item:
            scale = item["scale"]
            if isinstance(scale, bool) or not isinstance(scale, (int, float)):
                raise ValueError("%s.scale 必须是数值，收到 %r" % (at, scale,))
        if "seed" in item:
            seed = item["seed"]
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError("%s.seed 必须是整数（置换由它固定），收到 %r" % (at, seed,))
        spec = dict(item)
        spec["module"] = module.strip()
        label = str(spec.get("id") or arm_label(spec))
        if label in seen:
            raise ValueError("%s 的臂标签 %r 重复：同一轴上两个同名臂不可比" % (at, label))
        seen.add(label)
        arms.append({"id": label, "spec": spec, "label": label})
    return arms


def read_intervene_request_keys() -> Tuple[str, ...]:
    """``op=intervene`` 回传的读数清单：readout 探针的**原始读出**地址。

    PY-1 之后干预的读数不再是 hit/nll/entropy（那些是 L2），而是 logits 与 target：
    每条臂一次带改写的前向，回该臂读到的 logits/target，Δ 由 IR 求值。
    在函数里构造：模块级 dict 会被读成算子名单（PY-4）。

    **这份清单只用来检出缺量**：探针没交出声明的读数 ⇒ worker 出 error 行并计入
    ``done.n_errors``（FC0 §8-3 抓到的正是「缺量出了 error 行却没被数到」）。
    读数的**单位、轴、口径来自探针自己**，这里不抄第二份单位表：两份口径必然漂移。
    """
    return ("logits", "target", "eval_mask")
