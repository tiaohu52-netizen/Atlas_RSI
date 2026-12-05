"""worker_op_capture -- ``op=capture``：执行 `atlas.capture.taps/1`（一次前向 + 显式切片）。

抽头的产物是**在 IR 地址上读到的张量**（L1）：切片、摘要、落盘路径。
钩子一律在 ``finally`` 里移除；取不到模块 / 没触发钩子 / 摘要失败都写进逐 tap 结果，
不伪造 observed。声明里的 ``interventions`` 按 ``order`` 串行合成、同名 ``parallel_group``
的成员同时施加，作用写进**这次前向**；每个抽头按自己的 ``when.phase`` 取读数。

PY-9：命中次数为 0 的改写记 ``not_executed`` 并计入收据的 ``hits``，
不返回读数（原来只有 InterventionNoop 有这条纪律）。
"""
from __future__ import annotations

from typing import Any, Dict, List

from atlas_runtime.contract.generated import schema_id
from worker_contracts import required_port
from worker_inputs import optional_int, reject_unsupported_primitives
from worker_receipts import ExecutionCost

operation_description = "按 capture.taps 声明装抽头，在一个前向里取显式切片并落盘（L1 读数）。"
operation_when_not = "它是单次前向的抽头面，不做聚合也不做梯度：跨步骤编排用 compute_sequence；取不到模块或没触发钩子只记 missing/not_executed，不会补读数。"

operation_ports = {
    "inputs": {"declaration": required_port("capture_taps")},
}
operation_goals = [
   "按 capture.taps 声明抽头做一次前向并取显式切片", "抽头观测与切片落盘", "run capture taps with explicit slicing in one forward",
   "capture tap observations with payload digest", "抽头切片观测"]
operation_required = ["model"]
operation_effect = "write"  # Explicit out may retain payloads and tap sidecars.
operation_port_gap = "Capture returns one observe frame per tap. A single typed session requires measurement.capture."


def op_capture(session: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    """请求带 `declaration`（capture.taps 路径）与 `input_ids` ⇒ observe 行 + done。"""
    reject_unsupported_primitives(req)
    spec = str(req.get("model") or "")
    if not spec:
        raise ValueError("请求缺 model")
    from atlas_runtime import capture_taps

    declaration = capture_taps.load_declaration(req.get("declaration"))
    ids = req.get("input_ids")
    if ids is None:
        ids = [0]
    loaded = session.load(spec)
    model = getattr(loaded, "model", None)
    if model is None:
        raise ValueError("适配器没有返回模型：%s" % spec)
    manifest = getattr(loaded, "manifest", {}) or {}
    out = req.get("out")
    device = str(req.get("device") or getattr(session.args, "device", "cpu") or "cpu")
    cost = ExecutionCost(device=device, dtype=str(manifest.get("dtype") or ""),
                         seed=optional_int(req.get("seed"), "seed"),
                         model_digest=str(manifest.get("weight_hash") or ""),
                         ir_docs=[], ir_root_dir=str(req.get("ir_root") or ""))
    kwargs: Dict[str, Any] = {"out": str(out) if out else None, "device": device}
    sequence = optional_int(req.get("sequence"), "sequence")
    if sequence is not None:
        kwargs["sequence"] = int(sequence)
    attachment = None
    if "forward_observe" in req:
        from atlas_runtime.forward_observe import AttachedObservation

        attachment = AttachedObservation(model, req["forward_observe"])
        kwargs["forward_call"] = lambda tensor: attachment.run(input_ids=tensor)
    results, observe = capture_taps.run_capture(model, declaration,
                                               [int(item) for item in ids], **kwargs)
    cost.counted_forward(1)
    # 命中次数只记**声明里真报出来的**：没有 hits 字段的 tap 不折叠成 0（PY-6）。
    hits: Dict[str, int] = {}
    for item in results:
        if not isinstance(item, dict) or item.get("hits") is None:
            continue
        label = str(item.get("tap") or item.get("id") or "?")
        hits[label] = int(item["hits"])
    receipt = cost.receipt(hits=hits, extra={"op": "capture",
                                             "declaration": str(req.get("declaration") or "")})
    rows: List[Dict[str, Any]] = list(observe)
    rows.append({"done": {"n_rows": len(results), "n_skipped": 0,
                          "n_errors": sum(1 for item in results
                                          if item.get("status") != "observed"),
                          "elapsed_sec": round(receipt["elapsed_sec"], 3),
                          "peak_alloc_gib": receipt["peak_alloc_gib"],
                          "ir_digest": receipt["ir_digest"], "ir_missing": receipt["ir_missing"],
                          "model_digest": receipt["model_digest"], "device": receipt["device"],
                          "dtype": receipt["dtype"], "seed": receipt["seed"],
                          "hits": receipt["hits"], "n_forward": receipt["n_forward"],
                          "level": "l1"}})
    if attachment is not None:
        rows[-1]["done"]["output"] = {"schema": "application/json", "value": attachment.report()}
    return rows

# --------------------------------------------------------------------------- 诊断（归这条 op 自己）
def hint_of(req: Dict[str, Any]) -> str:
    return ("检查 declaration 是否是 capture.taps 契约（每 tap 必须有非空 "
            "selectors 与 when.event）、model 能否装载；取不到模块的 tap 以 missing 报出")
