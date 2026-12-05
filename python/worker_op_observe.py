"""worker_op_observe -- ``op=observe``：把 Atlas 节点计划挂到模型上，回**观测事件**。

事件行本身是节点层算出的在线统计（观测节点的摘要）；本 op 只做形状校验与搬运，
**不重算任何量**，并且每次调用都补一条 PY-9 的执行收据（设备 / dtype / 种子 /
前向次数 / 时间 / 显存峰值 / IR 引用）。

诚实性：``status`` 缺失就报错，不默认成 ok；``ok`` 必须同时带 value 与 unit。
"""
from __future__ import annotations

from typing import Any, Dict, List

from worker_inputs import event_status, finite_number, int_ids, optional_int, reject_unsupported_primitives, same_execution_device
from worker_receipts import ExecutionCost


operation_description = "把观测计划挂到模型上跑一次前向，回观测事件行与执行收据；只搬运节点算好的统计，不重算任何量。"
operation_when_not = "plan 与 model 都必填，请求 device 与 worker 实际 device 不一致会被拒；事件缺 status 时它报错而不是默认 ok，被丢弃的采集以 needs_backend 带原因上报。"

operation_effect = "read"
operation_required = ["model", "plan"]
operation_goals = [
   "把观测计划挂到模型上并回观测事件", "节点观测事件", "attach an observation plan to the model and stream events",
   "observation plan event stream with receipts", "观测计划事件"]
operation_port_gap = "An observation-plan path selects a stream of events and tap-specific readings."


def op_observe(session: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    """请求带 `plan`（观测图路径）与可选 `input_ids` ⇒ 一串 observe 行 + done。"""
    reject_unsupported_primitives(req)
    spec = str(req.get("model") or "")
    if not spec:
        raise ValueError("请求缺 model")
    plan_path = str(req.get("plan") or "")
    if not plan_path:
        raise ValueError("op=observe 必须给 plan（观测计划 JSON 路径）")
    from atlas_runtime.nodes import GenerationSession, load_plan

    loaded = session.load(spec)
    model = getattr(loaded, "model", None)
    manifest = getattr(loaded, "manifest", {}) or {}
    if model is None:
        raise ValueError("适配器没有返回模型：%s" % spec)
    specs = load_plan(plan_path)
    dtype = str(req.get("dtype") or manifest.get("dtype") or "")
    cost = ExecutionCost(device=session.device, dtype=dtype,
                         seed=optional_int(req.get("seed"), "seed"),
                         model_digest=str(manifest.get("weight_hash") or ""),
                         ir_docs=[], ir_root_dir=str(req.get("ir_root") or ""))
    events: List[Dict[str, Any]] = []

    def collect(event) -> None:
        """把一条 ObservationEvent 折成协议的 observe 行（状态一律如实上报）。"""
        row: Dict[str, Any] = {"node": event.node_id}
        port = (event.provenance or {}).get("port") or ""
        if port:
            row["port"] = port
        stats = event.stats or {}
        if event.dropped:
            row["status"] = "needs_backend"
            row["reason"] = event.reason or "capture dropped"
        elif "mean" in stats:
            row["status"] = "ok"
            row["value"] = finite_number(stats["mean"], "observe %s.mean" % event.node_id)
            row["unit"] = "norm"
            numel = stats.get("numel")
            row["sample_count"] = None if numel is None else int(numel)
        elif stats.get("value") is not None:
            row["status"] = "ok"
            row["value"] = finite_number(stats["value"], "observe %s.value" % event.node_id)
            row["unit"] = "scalar"
        else:
            status = event.status
            if not isinstance(status, str) or not status:
                raise ValueError("observe %s 缺 status（malformed event 不得默认为 ok）" % event.node_id)
            row["status"] = status
            row["reason"] = event.reason or "该相位没有可上报的值"
        if event.provenance:
            module_path = event.provenance.get("module_path")
            if module_path:
                row["module_path"] = module_path
        events.append({"observe": row})

    session_obj = GenerationSession(model, manifest, specs, callback=collect)
    session_obj.attachment.attach()
    try:
        import torch
        ids = req.get("input_ids")
        if ids is None:
            ids = [0]
        ids = int_ids(ids, "input_ids")
        requested_device = req.get("device")
        device = str(requested_device or session.device or "cpu")
        if requested_device is not None and not same_execution_device(device, str(session.device)):
            raise ValueError("请求 device=%s 与 worker 实际 device=%s 不一致" % (device, session.device))
        effective_device = "cpu" if device == "auto" else device
        tensor = torch.tensor([ids], dtype=torch.long, device=effective_device)
        actual_device = str(tensor.device)
        if not same_execution_device(actual_device, effective_device):
            raise ValueError("执行 device=%s 与请求 device=%s 不一致" % (actual_device, device))
        with torch.no_grad():
            model(input_ids=tensor)
        cost.counted_forward(1)
    finally:
        session_obj.close()

    out: List[Dict[str, Any]] = list(events)
    receipt = cost.receipt(extra={"op": "observe", "plan": plan_path})
    out.append({"done": {"n_rows": 1, "n_skipped": 0, "n_errors": 0,
                         "elapsed_sec": round(receipt["elapsed_sec"], 3),
                         "peak_alloc_gib": receipt["peak_alloc_gib"],
                         "ir_digest": receipt["ir_digest"], "ir_missing": receipt["ir_missing"],
                         "model_digest": receipt["model_digest"], "device": receipt["device"],
                         "dtype": receipt["dtype"], "seed": receipt["seed"],
                         "hits": receipt["hits"], "n_forward": receipt["n_forward"],
                         "level": "l1"}})
    return out
