"""atlas_runtime.capture_taps -- 采集抽头执行器（零训练的前向抽头）。

声明形状是 Rust 的 ``atlas.capture.taps/1``；执行器做四件事：把 ``tensor``
地址解析成真实模块、按显式 selectors 取切片、把声明的 ``interventions`` 施加到
这次前向、按抽头自己的 ``when.phase`` 取那一份读数写回
``atlas.capture.result/1``。没有 selectors 的抽头直接拒绝（禁止整张量）。

读数的来源只有两种，都由声明决定：``before`` 读模块自己产出的值，
``after_intervention`` 读施加完声明干预之后的值。声明里没有干预却要求
``after_intervention``，就是没有这么一份读数 —— 执行器拒绝，而不是拿未干预的
值冒充干预后的值。

``interventions[].kind`` 在契约里是开放字符串（atlas 不解释它，见
``crates/atlas-process/src/capture.rs``），语义只由执行器在这张表里定义一次：
每个 kind 给出它必须从 ``meta`` 拿到的数值参数，以及它对被作用区域的仿射作用
``x -> a * x + b``。表之外的 kind 一律拒绝。仿射形式同时给出并行组的合成规则：
同组即「同时施加」，所以成员必须两两可交换，否则合成结果取决于列表顺序，
而声明并没有说哪个顺序。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple
from .contract.generated import schema_id
from . import data_tables, ir_fold

SCHEMA_CAPTURE_TAPS = schema_id("capture_taps")
SCHEMA_CAPTURE_RESULT = schema_id("capture_result")

#: 执行器词表的**表名**（名单本身在 ``atlas_runtime/data/capture_taps.json``：
#: 允许的状态、读数时刻、默认摘要、干预 kind 与各自的仿射系数）。把名单写在源码里
#: 就是 PY-4 禁止的「以字符串名单据此分派」，也是 PY-5 禁止的「代码持有词表」；
#: 仿射系数是**声明的数**（口径），写死在代码里同时违反 PY-6 的精神。
TABLE = "capture_taps"


def _vocabulary(key: str) -> List[str]:
    """表里的一个名单（惰性读：模块导入不碰磁盘，PY-10）。"""
    return data_tables.names(TABLE, key)


#: 契约里唯一表示「读干预之后」的 phase；其余 phase 值读模块自己产出的值。
#: 名字取自数据表（惰性：模块导入不碰磁盘，PY-10），不是源码里的字面量。
def after_intervention_phase() -> str:
    return str(data_tables.entries(TABLE, "after_intervention_phase"))


#: 有干预施加的站点上，执行器只认这两个读数时刻（``atlas.capture.taps/1`` 的 TapPhase）。
def known_phases() -> List[str]:
    return _vocabulary("known_phases")


def intervention_kinds() -> List[str]:
    """执行器实现了的干预 kind（表之外的 kind 一律拒绝）。"""
    return sorted(data_tables.entries(TABLE, "intervention_kinds"))


def _affine_coefficient(spec: Any, meta: Dict[str, Any]) -> float:
    """仿射系数的取值：字面数 ⇒ 直接用；``{"meta": "<参数名>"}`` ⇒ 从声明的 meta 取。

    「系数从哪来」由数据声明，不是 Python 里的 lambda —— 每个 kind 的必填参数
    与它对被作用区域的作用 ``x -> a*x + b`` 都是**口径**，进数据不进代码。
    """
    if isinstance(spec, dict):
        key = str(spec["meta"])
        value = meta.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError("meta.%s 必须是数值，声明给的是 %r" % (key, value))
        return float(value)
    if isinstance(spec, bool) or not isinstance(spec, (int, float)):
        raise ValueError("数据表里的仿射系数必须是数或 {meta: 参数名}，得到 %r" % (spec,))
    return float(spec)


def _default_summary() -> List[str]:
    return _vocabulary("default_summary")


def load_declaration(source: Any) -> Dict[str, Any]:
    if isinstance(source, dict):
        return source
    if not source:
        raise ValueError("capture 需要 declaration（对象或 JSON 文件路径）")
    with open(str(source), encoding="utf-8") as handle:
        return json.load(handle)


def _tap_direction(tap: Dict[str, Any]) -> str:
    """Read-only observation point: module output (default) or module input."""
    meta = tap.get("meta")
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        raise ValueError("tap %r 的 meta 必须是对象" % tap.get("id"))
    direction = str(meta.get("direction") or "output")
    if direction not in ("input", "output"):
        raise ValueError("tap %r 的 meta.direction 必须是 input/output，得到 %r"
                         % (tap.get("id"), direction))
    return direction


def _first_tensor_input(value: Any) -> Any:
    """First positional tensor of a pre-hook args tuple; None when absent."""
    import torch
    while isinstance(value, (tuple, list)):
        if not value:
            return None
        value = value[0]
    return value if torch.is_tensor(value) else None


def _declaration_errors(declaration: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if declaration.get("schema") != SCHEMA_CAPTURE_TAPS:
        errors.append("schema 必须是 %s" % SCHEMA_CAPTURE_TAPS)
    taps = declaration.get("taps")
    if not isinstance(taps, list) or not taps:
        errors.append("taps 不能为空")
        return errors
    seen = set()
    targets = {
        str(item.get("target"))
        for item in (declaration.get("interventions") or [])
        if isinstance(item, dict)
    }
    for index, tap in enumerate(taps):
        at = "taps[%d]" % index
        if not isinstance(tap, dict):
            errors.append("%s 必须是对象" % at)
            continue
        tap_id = tap.get("id")
        if not isinstance(tap_id, str) or not tap_id.strip():
            errors.append("%s.id 不能为空" % at)
        elif tap_id in seen:
            errors.append("%s.id 重复：%s" % (at, tap_id))
        else:
            seen.add(tap_id)
        if not isinstance(tap.get("tensor"), str) or not tap["tensor"].strip():
            errors.append("%s.tensor 不能为空" % at)
        selectors = tap.get("selectors")
        if not isinstance(selectors, list) or not selectors:
            errors.append("%s.selectors 不能为空（禁止整张量）" % at)
        payload = tap.get("payload")
        if not isinstance(payload, dict) or payload.get("mode") not in ("summary", "slice", "full"):
            errors.append("%s.payload.mode 必须是 summary/slice/full" % at)
        when = tap.get("when")
        if not isinstance(when, dict):
            errors.append("%s.when 必须是对象（event 与 phase 都由声明给出）" % at)
        else:
            if not when.get("event"):
                errors.append("%s.when.event 不能为空" % at)
            if not when.get("phase"):
                errors.append("%s.when.phase 不能为空（读数时刻由声明给出）" % at)
        try:
            direction = _tap_direction(tap)
        except ValueError as exc:
            errors.append("%s.%s" % (at, exc))
        else:
            field = (tap.get("meta") or {}).get("output_field")
            if field is not None and (not isinstance(field, str) or not field or direction != "output" or tap_id in targets):
                errors.append("%s.meta.output_field requires a named, read-only output field" % at)
            if direction == "input":
                if tap_id in targets:
                    errors.append("%s 是输入抽头，不能被输出干预改写" % at)
                if isinstance(when, dict) and when.get("phase") == after_intervention_phase():
                    errors.append("%s 是输入抽头，只支持 before 读数" % at)
    errors.extend(_intervention_errors(declaration))
    return errors


# --------------------------------------------------------------------- 干预
def _intervention_affine(item: Dict[str, Any]) -> Tuple[float, float]:
    """把一条干预写成对它所作用区域的仿射 ``x -> a * x + b``（系数由数据表声明）。"""
    kind = item.get("kind")
    table = data_tables.entries(TABLE, "intervention_kinds")
    if not isinstance(kind, str) or kind not in table:
        raise ValueError("kind=%r 不在执行器实现的干预里（%s）"
                         % (kind, "、".join(intervention_kinds())))
    row = table[kind]
    meta = item.get("meta")
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        raise ValueError("meta 必须是对象，得到 %s" % type(meta).__name__)
    absent = [str(name) for name in row.get("required_meta", [])
              if not isinstance(meta.get(name), (int, float)) or isinstance(meta.get(name), bool)]
    if absent:
        raise ValueError("kind=%s 需要 meta 里的数值参数 %s，声明没有给"
                         % (kind, "、".join(absent)))
    return (_affine_coefficient(row["a"], meta), _affine_coefficient(row["b"], meta))


def _compose_step(members: List[Dict[str, Any]]) -> Tuple[float, float]:
    """把「一步」合成成一个仿射作用；一步里的多个成员是并行组成员。

    并行组按声明是**同时施加**，所以成员必须两两可交换：不可交换的两条没有
    「同时」的结果（谁先谁后的答案不一样），而声明并没有说谁先。
    """
    maps = [(str(item["id"]), _intervention_affine(item)) for item in members]
    for position, (first, (a1, b1)) in enumerate(maps):
        for second, (a2, b2) in maps[position + 1:]:
            if a1 * b2 + b1 != a2 * b1 + b2:
                raise ValueError(
                    "parallel_group 里的 %s 与 %s 不可交换：先 %s 后 %s 得 %g，先 %s 后 %s 得 %g。"
                    "同时施加没有确定结果；要按顺序合成就去掉 parallel_group 并给出不同的 order"
                    % (first, second, first, second, a2 * b1 + b2,
                       second, first, a1 * b2 + b1))
    total_a, total_b = 1.0, 0.0
    for _name, (a, b) in maps:
        total_a, total_b = a * total_a, a * total_b + b
    return total_a, total_b


def _composition_plan(interventions: List[Dict[str, Any]]) -> Dict[
        str, List[Tuple[List[str], Tuple[float, float]]]]:
    """合成 ``{tap_id: [每一步的 (干预 id 列表, 合成仿射), ...]}``。

    步骤之间按显式 ``order`` 串行（小者先）；同名 ``parallel_group`` 的**连续**成员
    合成一步同时施加。
    """
    ordered = sorted(interventions, key=lambda item: int(item["order"]))
    runs: List[Tuple[Optional[str], List[Dict[str, Any]]]] = []
    for item in ordered:
        group = item.get("parallel_group")
        if group is not None and runs and runs[-1][0] == group:
            runs[-1][1].append(item)
        else:
            runs.append((group if isinstance(group, str) else None, [item]))
    runs_per_group: Dict[str, int] = {}
    for group, _members in runs:
        if group is not None:
            runs_per_group[group] = (runs_per_group[group] + 1) if group in runs_per_group else 1
    for group, count in sorted(runs_per_group.items()):
        if count > 1:
            raise ValueError(
                "parallel_group %r 的成员在 order 序列上不连续（被分成了 %d 段）；"
                "一个并行组只能在一步里同时施加" % (group, count))
    plan: Dict[str, List[Tuple[List[str], Tuple[float, float]]]] = {}
    for _group, members in runs:
        targets = {str(item["target"]) for item in members}
        if len(targets) > 1:
            raise ValueError("parallel_group %r 的成员指向不同的 target %s；同时施加必须落在同一个抽头"
                             % (members[0].get("parallel_group"), "、".join(sorted(targets))))
        step = [str(item["id"]) for item in members], _compose_step(members)
        plan.setdefault(str(members[0]["target"]), []).append(step)
    return plan


def _declared_interventions(declaration: Dict[str, Any]) -> List[Dict[str, Any]]:
    """声明里的干预列表；契约把它默认成空数组。

    条目形状（必须是对象、id/kind/target/order 齐不齐）由 ``_declaration_errors``
    在跑前向之前拒绝，这里不再自己筛一遍——否则坏条目会被静默丢掉。
    """
    items = declaration.get("interventions")
    if items is None:
        return []
    if not isinstance(items, list):
        raise ValueError("interventions 必须是数组，得到 %s" % type(items).__name__)
    return items


def _intervention_errors(declaration: Dict[str, Any]) -> List[str]:
    """只读声明的干预合约检查（不跑前向）。

    与 ``crates/atlas-process/src/capture.rs`` 的 ``declaration_violations`` 同口径：
    id/kind/target 必填、target 必须是声明的抽头、``order`` 必填且唯一（否则串行
    合成有歧义）、并行组要有名字；在此之上加上执行器自己的两条：kind 必须在
    实现的集合里，且要求「干预之后」读数的抽头真的有干预落在它身上。
    """
    errors: List[str] = []
    items = declaration.get("interventions")
    if items is None:
        items = []
    if not isinstance(items, list):
        return ["interventions 必须是数组，得到 %s" % type(items).__name__]
    taps = [tap for tap in declaration.get("taps") or [] if isinstance(tap, dict)]
    tap_ids = {str(tap.get("id")) for tap in taps}
    orders = set()
    for index, item in enumerate(items):
        at = "interventions[%d]" % index
        if not isinstance(item, dict):
            errors.append("%s 必须是对象" % at)
            continue
        for key in ("id", "kind", "target"):
            value = item.get(key)
            if not isinstance(value, str) or not value.strip():
                errors.append("%s.%s 不能为空" % (at, key))
        order = item.get("order")
        if isinstance(order, bool) or not isinstance(order, int) or order < 0:
            errors.append("%s.order 必须是非负整数（串行合成的先后由声明给出）" % at)
        elif order in orders:
            errors.append("%s.order=%d 被声明了两次；串行合成会有歧义" % (at, order))
        else:
            orders.add(order)
        target = item.get("target")
        if isinstance(target, str) and target.strip() and target not in tap_ids:
            errors.append("%s.target=%r 不是声明里的抽头 id（声明的抽头：%s）"
                          % (at, target, "、".join(sorted(tap_ids))))
        if "parallel_group" in item and (not isinstance(item["parallel_group"], str)
                                         or not item["parallel_group"].strip()):
            errors.append("%s.parallel_group 是空值；要么去掉，要么给组名" % at)
        try:
            _intervention_affine(item)
        except (ValueError, KeyError, TypeError) as exc:
            errors.append("%s（id=%s）：%s" % (at, item.get("id"), exc))
    if not errors:
        try:
            _composition_plan(items)
        except ValueError as exc:
            errors.append(str(exc))
    targets = {str(item.get("target")) for item in items if isinstance(item, dict)}
    phases = known_phases()
    after = after_intervention_phase()
    for index, tap in enumerate(taps):
        phase = (tap.get("when") or {}).get("phase")
        if not isinstance(phase, str) or not phase.strip():
            continue                       # 缺 phase 已经在抽头检查里报过
        tap_id = str(tap.get("id"))
        if phase == after and tap_id not in targets:
            errors.append("taps[%d].when.phase=%r 要读干预之后的值，但没有 interventions 的"
                          " target 落在抽头 %s 上；没有可施加的干预就没有这份读数"
                          % (index, phase, tap_id))
        elif phase not in phases and tap_id in targets:
            errors.append("taps[%d].when.phase=%r 不是执行器能区分的读数时刻（%s），"
                          "而抽头 %s 上有声明的干预；该读干预前还是干预后由声明决定，不能猜"
                          % (index, phase, "、".join(phases), tap_id))
    return errors


def _module_path(tensor: str) -> str:
    text = str(tensor)
    return text.split(":", 1)[1] if text.startswith("activation:") else text


def _axis_index(axis: Any, ndim: int) -> int:
    if axis in ("dim", "last", "channel"):
        return ndim - 1
    if axis in ("batch",):
        return 0
    if axis in ("position", "seq", "token"):
        return 1 if ndim > 1 else 0
    try:
        value = int(axis)
    except (TypeError, ValueError):
        raise ValueError("不认识的 selector axis：%r" % (axis,))
    if value < 0:
        value += ndim
    if value < 0 or value >= ndim:
        raise ValueError("selector axis %r 越界（ndim=%d）" % (axis, ndim))
    return value


def _select(tensor, selectors: List[Dict[str, Any]]):
    view = tensor
    for selector in selectors:
        axis = _axis_index(selector.get("axis"), view.ndim)
        index = selector.get("index") or {}
        if "at" in index:
            raw = int(index["at"])
            position = raw + view.shape[axis] if raw < 0 else raw
            if position < 0 or position >= view.shape[axis]:
                raise ValueError("selector at=%d 越界（axis %d 长 %d）"
                                 % (raw, axis, view.shape[axis]))
            # narrow 而不是 index_select：形状和取值都一样，但结果是站点张量上的
            # **视图**，声明的干预因此能真的写进这次前向，而不是写在一份拷贝里。
            view = view.narrow(axis, position, 1)
        elif "range" in index:
            start = int(index["range"]["start"])
            end = int(index["range"]["end"])
            length = view.shape[axis]
            start = start + length if start < 0 else start
            end = end + length if end < 0 else end
            if start < 0 or end < start or end >= length:
                raise ValueError("selector range=[%d,%d] 越界（axis %d 长 %d）"
                                 % (start, end, axis, length))
            view = view.narrow(axis, start, end - start + 1)
        else:
            raise ValueError("selector index 必须是 {at} 或 {range}")
    return view


def _summaries(tensor, requested: List[str]) -> Dict[str, Any]:
    """抽头摘要：每个量都是**同一条读数的 IR 折叠**（PY-1），名字到公式的映射在数据表里。

    以前这里是一条 ``if name == "mean": np.mean(...)`` 的名字分派链（PY-4 的第二门语言），
    算术又写在 Python 里（PY-1）。现在：声明要哪些量 ⇒ ``data/summary_formulas.json`` 给出
    每条量用库里哪条公式 ⇒ 一份 ``atlas.computation/2``（多节点多输出）交 ``atlas compute
    run`` 求值 ⇒ 结果自带 ``derivation``（公式、实参、求值者），Rust 消费端能直接追溯
    （内部计算设计 §8 阶段 I 第 3 条的 provenance 协议）。
    """
    names = [str(name) for name in (requested or _default_summary())]
    folded = ir_fold.fold_tensor(tensor.detach().to("cpu").float().tolist(), names)
    out: Dict[str, Any] = {}
    for name in names:
        value = folded[name]["value"]
        # 折叠量是数；形状事实（shape / numel / rank）是整数或整数列表，原样交出。
        out[name] = value if isinstance(value, (list, int)) else float(value)
    return out


def _site_meta(tap: Dict[str, Any], applied: List[str]) -> Dict[str, Any]:
    """结果里要能说清：这份读数是哪个时刻的、该站点上实际施加了哪些干预。"""
    when = tap.get("when") or {}
    return {"phase": str(when.get("phase")), "interventions": list(applied)}


def _result(tap: Dict[str, Any], status: str, sequence: int, *,
            tensor=None, reason: Optional[str] = None,
            out_dir: Optional[str] = None,
            store_dir: Optional[str] = None,
            meta: Optional[Dict[str, Any]] = None,
            frame: str = "output") -> Dict[str, Any]:
    payload_mode = (tap.get("payload") or {}).get("mode", "summary")
    result: Dict[str, Any] = {
        "schema": SCHEMA_CAPTURE_RESULT,
        "tap": str(tap.get("id")),
        "status": status,
        "dtype": "" if tensor is None else str(tensor.dtype).replace("torch.", ""),
        "shape": [] if tensor is None else [int(v) for v in tensor.shape],
        "payload": {"mode": payload_mode,
                    "reason": reason or ("summary_only" if payload_mode == "summary" else None)},
        "summary": {},
        "frame": frame,
        "sequence": sequence,
        "meta": dict(meta) if meta else {},
    }
    if result["payload"]["reason"] is None:
        result["payload"].pop("reason")
    if tensor is None:
        return result
    try:
        result["summary"] = _summaries(tensor, list(tap.get("summary") or []))
    except Exception as exc:  # summary failure is data, not a traceback
        result["status"] = "error"
        result["payload"]["reason"] = "summary failed: %s" % exc
    if payload_mode in ("slice", "full"):
        data = tensor.detach().to("cpu").contiguous().numpy().tobytes()
        if store_dir:
            from .forward_cache import put_blob

            result["digest"] = put_blob(store_dir, data)
            result["store"] = store_dir
        else:
            result["digest"] = "sha256:" + hashlib.sha256(data).hexdigest()
        if out_dir:
            path = os.path.join(out_dir, result["digest"][7:] + ".bin")
            with open(path, "wb") as output:
                output.write(data)
    return result


def run_capture(model, declaration: Dict[str, Any], input_ids: List[int], *,
                out: Optional[str] = None, device: str = "cpu",
                store: Optional[str] = None,
                sequence: int = 0, forward_call=None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run one forward and return (results, observe_rows).

    声明的干预在同一次前向里施加：站点钩子先记下模块自己产出的值，再把干预写到
    这次前向的张量上并交给下游模块；每个抽头按自己的 ``when.phase`` 取那一份读数
    （``before`` ⇒ 模块产出的值，``after_intervention`` ⇒ 施加完该站点干预之后的值）。
    施加不上（输出不是张量、切片不成立）就是这一抽头的 error 行加原因，
    不会退化成「拿产出值冒充干预后的值」。
    ``before`` 按契约是「任何干预施加之前」，所以它取的是该模块第一个钩子收到的输出；
    同一模块上挂多个抽头时，后一个抽头的干预在前一个的结果上继续施加（按声明顺序），
    它的 ``after_intervention`` 读到的就是这两步都施加完的值。
    """
    import torch

    # store 参数经局部别名穿透到全部 _result 调用点：载荷写进 atlas-store 布局
    # 由显式声明触发（capture 请求里的 `store` 字段），不声明就是原语义。
    def _result_with_store(*args, **kwargs):
        return _result(*args, store_dir=store, **kwargs)

    errors = _declaration_errors(declaration)
    if errors:
        raise ValueError("采集声明不合约：%s" % "；".join(errors))
    if out:
        os.makedirs(out, exist_ok=True)
    modules = dict(model.named_modules())
    plan = _composition_plan(_declared_interventions(declaration))
    taps = list(declaration.get("taps") or [])
    sites: Dict[str, Dict[str, Any]] = {}
    produced: Dict[str, Any] = {}          # 模块路径 -> 它自己产出的输出（第一个钩子看到的）
    handles = []
    results: List[Dict[str, Any]] = []
    for tap in taps:
        tap_id = str(tap["id"])
        direction = _tap_direction(tap)
        path = _module_path(tap["tensor"])
        module = modules.get(path)
        steps = plan.get(tap_id) or []
        applied = [name for identifiers, _step in steps for name in identifiers]
        if module is None:
            reason = "module not found: %s" % path
            if applied:
                reason += "（声明的干预 %s 在这个站点没有施加）" % "、".join(applied)
            results.append(_result_with_store(tap, "missing", sequence, reason=reason, out_dir=out,
                                   meta=_site_meta(tap, applied), frame=direction))
            continue
        selectors = list(tap.get("selectors") or [])

        if direction == "input":
            def input_hook(_module, args, tap_id=tap_id, selectors=selectors):
                raw = _first_tensor_input(args)
                if raw is None:
                    sites[tap_id] = {"before": None, "after": None, "applied": [],
                                     "error": "module input is not a tensor"}
                    return None
                try:
                    selected = _select(raw, selectors)
                    sites[tap_id] = {"before": selected.detach().clone(),
                                     "after": None, "applied": [], "selected": True}
                except Exception as exc:
                    sites[tap_id] = {"before": None, "after": None, "applied": [],
                                     "error": "输入抽头选择失败：%s" % exc}
                return None
            handles.append(module.register_forward_pre_hook(input_hook))
            continue

        def hook(_module, _inputs, output, tap_id=tap_id, selectors=selectors,
                 steps=steps, applied=applied, path=path, field=(tap.get("meta") or {}).get("output_field")):
            raw = produced.setdefault(path, output)   # 第一个钩子看到的是模块自己产出的值
            if not steps:
                if field is not None:
                    if not isinstance(raw, dict) or not torch.is_tensor(raw.get(field)):
                        sites[tap_id] = {"error": "missing tensor output field %r" % field, "applied": []}
                        return output
                    raw = raw[field]
                sites[tap_id] = {"before": raw, "after": None, "applied": []}
                return output
            if not torch.is_tensor(output):
                sites[tap_id] = {"before": raw, "after": None, "applied": [],
                                 "error": "站点输出不是张量（%s），声明的干预 %s 无法施加"
                                          % (type(output).__name__, "、".join(applied))}
                return output
            worked = output.clone()
            try:
                region = _select(worked, selectors)
                for _identifiers, (a, b) in steps:
                    region.mul_(a).add_(b)
            except Exception as exc:                 # 施加失败是数据：写进这一抽头的结果
                sites[tap_id] = {"before": raw, "after": None, "applied": [],
                                 "error": "声明的干预 %s 施加失败：%s"
                                          % ("、".join(applied), exc)}
                return output
            sites[tap_id] = {"before": raw, "after": worked, "applied": applied}
            return worked
        handles.append(module.register_forward_hook(hook))
    tensor = torch.tensor([list(input_ids)], dtype=torch.long)
    if device != "cpu" and torch.cuda.is_available():
        tensor = tensor.to(device)
    try:
        with torch.no_grad():
            if forward_call is None:
                model(input_ids=tensor)
            else:
                forward_call(tensor)  # caller supplies explicit positions / a fresh prefix cache
    finally:
        for handle in handles:
            handle.remove()
    for tap in taps:
        tap_id = str(tap["id"])
        direction = _tap_direction(tap)
        if any(item["tap"] == tap_id for item in results):
            continue
        site = sites.get(tap_id)
        if site is None:
            results.append(_result_with_store(tap, "error", sequence,
                                   reason="hook did not fire for %s" % tap_id, out_dir=out,
                                   meta=_site_meta(tap, []), frame=direction))
            continue
        meta = _site_meta(tap, site["applied"])
        if site.get("error"):
            results.append(_result_with_store(tap, "error", sequence, reason=site["error"],
                                   out_dir=out, meta=meta, frame=direction))
            continue
        phase = str(tap["when"]["phase"])
        source = site["after"] if phase == after_intervention_phase() else site["before"]
        try:
            selected = source if site.get("selected") else _select(
                source, tap.get("selectors") or [])
            results.append(_result_with_store(tap, "observed", sequence, tensor=selected,
                                   out_dir=out, meta=meta, frame=direction))
        except Exception as exc:
            results.append(_result_with_store(tap, "error", sequence, reason=str(exc),
                                   out_dir=out, meta=meta, frame=direction))
    observe: List[Dict[str, Any]] = []
    for item in results:
        row: Dict[str, Any] = {"node": item["tap"], "status": item["status"]}
        if item["status"] == "observed":
            mean = item["summary"].get("mean")
            if mean is not None:
                row["value"] = mean
                row["unit"] = "scalar"
                # 这份 mean 是在多少个元素上算的：observed 的结果一定带着测到的
                # shape，元素数就是它的乘积。声明里没写 summary "numel" 不等于
                # 样本数是 0。
                row["sample_count"] = math.prod(int(v) for v in item["shape"])
            elif item.get("digest"):
                # A retained slice is an observed value, even when the caller
                # didn't ask for a mean. Publish its actual content address.
                row.update(status="ok", value=item["digest"], unit="content_digest")
            else:
                row["status"] = "missing"
                row["reason"] = "summary has no mean"
        else:
            row["reason"] = item["payload"].get("reason") or item["status"]
        row["module_path"] = _module_path(str(next(
            (tap["tensor"] for tap in declaration["taps"] if tap["id"] == item["tap"]), "")))
        observe.append({"observe": row})
    if out:
        for item in results:
            path = os.path.join(out, "tap_%s.json" % item["tap"].replace("/", "_"))
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(item, handle, ensure_ascii=False, indent=1)
    return results, observe
