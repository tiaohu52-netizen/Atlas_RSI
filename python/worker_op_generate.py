"""worker_op_generate -- ``op=generate``：贪心生成 + KV-cache 对账 + 节点观测事件。

生成路径本身是模型的**执行**（前向、cache 增长），不是派生算术 ⇒ 属于 worker 的合法职责。
本 op 交出的仍然是执行事实：token 序列、相位、cache 长度、观测事件 ——
外加 PY-9 的执行收据（IR 引用、模型摘要、设备、dtype、种子、前向次数、时间、显存峰值）。

PY-6 纪律：省略的参数就是省略（`max_new_tokens` 不给就报错），
读不到的 cache 长度记 None / undetermined，不补 0。
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from worker_inputs import event_status, int_ids, optional_int, reject_unsupported_primitives, same_execution_device
from worker_receipts import ExecutionCost

operation_description = "贪心生成一段 token，并把生成相位与 KV cache 长度作为观测事实对账出来。"
operation_when_not = "不给 max_new_tokens 就不生成（宁可报错也不默认预算）；生成路径不暴露 cache 时只会回 needs_backend/undetermined，相位读不到时回 missing。"

operation_effect = "read"
operation_required = ["model", "input_ids", "max_new_tokens"]
operation_goals = [
   "贪心生成 token 并对账 KV cache", "生成序列与缓存长度", "greedy generation with KV cache reconciliation",
   "generate tokens and report cache counters", "贪心生成与 KV cache 对账"]
operation_port_gap = "Generated token sequences, optional phase observations and cache counters use separate stream records."


def _cache_row(cache: Dict[str, Any]) -> Dict[str, Any]:
    """把 cache 对账结果折成一条 observe 行（状态按读到的事实，不按便利）。"""
    supported = bool(cache.get("supported"))
    final_len = cache.get("final_len")
    if supported and final_len is not None:
        row = {"node": "generation.cache", "status": "ok",
               "value": float(final_len), "unit": "token", "sample_count": 1}
    elif supported:
        row = {"node": "generation.cache", "status": "undetermined",
               "reason": cache.get("reason") or "cache in use but length is unreadable"}
    else:
        row = {"node": "generation.cache", "status": "needs_backend",
               "reason": cache.get("reason") or "generation path does not expose a KV cache"}
    row["meta"] = {key: cache.get(key) for key in
                   ("requested", "supported", "prefill_len", "decode_steps", "final_len",
                    "consistent", "length_observable", "source", "reason", "positions", "lengths")}
    return row


def _phase_row(entry: Dict[str, Any]) -> Dict[str, Any]:
    step = entry.get("step")
    row = {"node": "generation.phase", "status": "ok",
           "value": float(entry.get("sequence_len")), "unit": "token",
           "sample_count": 1, "phase": entry.get("phase")}
    if step is not None:
        row["step"] = int(step)
        row["index"] = int(step) + 1
    row["cache_supported"] = bool(entry.get("cache_supported"))
    if entry.get("cache_len") is not None:
        row["cache_len"] = int(entry["cache_len"])
    row["meta"] = {"forward": entry.get("forward"), "input_len": entry.get("input_len"),
                   "position": entry.get("position")}
    return row


def _sequence_tokens(result: Any, prompt: List[int], max_new: int) -> List[int]:
    """生成序列：必须是整数 token，必须保留完整 prompt，新增长度必须在预算内。"""
    sequences = result.get("sequences") if isinstance(result, dict) else result
    if hasattr(sequences, "detach"):
        sequences = sequences.detach().cpu().tolist()
        if sequences and not isinstance(sequences[0], list):
            sequences = [sequences]
    if not isinstance(sequences, (list, tuple)) or len(sequences) != 1:
        raise ValueError("generation result.sequences 必须是恰好一行")
    sequence_obj = sequences[0]
    if hasattr(sequence_obj, "detach"):
        raw = sequence_obj.detach().cpu().tolist()
    elif isinstance(sequence_obj, (list, tuple)):
        raw = list(sequence_obj)
    else:
        raise ValueError("generation sequence 必须是 tensor 或 token 列表")
    if not isinstance(raw, list) or any(isinstance(v, bool) or not isinstance(v, int) for v in raw):
        raise ValueError("generation sequence 必须是整数 token 序列")
    generated = [int(v) for v in raw]
    if generated[:len(prompt)] != prompt:
        raise ValueError("generation sequence 未保留完整 prompt")
    n_new = len(generated) - len(prompt)
    if n_new < 1 or n_new > max_new:
        raise ValueError("generation 新增长度 %d 不在 1..%d 内" % (n_new, max_new))
    return generated


def _observation_row(event: Any) -> Dict[str, Any]:
    from atlas_runtime.nodes.aggregate import MARKER_OPS

    if isinstance(event, dict):
        row = dict(event)
        if row.get("event") not in MARKER_OPS:
            event_status(row, "generate event")
        return {"observe": row}

    stats = event.stats or {}
    row = {"node": event.node_id}
    numel = stats.get("numel")
    if event.dropped:
        row.update(status="needs_backend", reason=event.reason or "capture dropped")
    elif "mean" in stats:
        row.update(status="ok", value=stats["mean"], unit="norm",
                   sample_count=(None if numel is None else int(numel)))
    elif event.status:
        row.update(status=event.status, reason=event.reason or event.status)
    else:
        row.update(status="missing", reason="生成期间没有可上报的值")
    port = (event.provenance or {}).get("port")
    if port:
        row["port"] = port
    return {"observe": row}


def op_generate(session: Any, req: Dict[str, Any], *,
                emit_observation: Optional[Callable[[Dict[str, Any]], None]] = None) -> List[Dict[str, Any]]:
    """低内存贪心生成，可选节点/token 观测 ⇒ observe 行 + done（带收据）。"""
    reject_unsupported_primitives(req)
    spec = str(req.get("model") or "")
    if not spec:
        raise ValueError("请求缺 model")
    ids = int_ids(req.get("input_ids"), "input_ids")
    max_new = optional_int(req.get("max_new_tokens"), "max_new_tokens")
    if max_new is None or max_new < 1:
        raise ValueError("max_new_tokens 必须是正整数（省略就不生成：不给预算就不跑）")
    use_cache = req.get("use_cache")
    if use_cache is None:
        use_cache = True
    if not isinstance(use_cache, bool):
        raise ValueError("use_cache 必须是布尔值")
    loaded = session.load(spec, adapter=str(req.get("adapter") or ""))
    model = getattr(loaded, "model", None)
    if model is None:
        raise ValueError("适配器没有返回模型：%s" % spec)
    manifest = getattr(loaded, "manifest", {}) or {}
    from atlas_runtime.nodes import GenerationSession, load_plan

    plan = req.get("plan")
    if plan and not isinstance(plan, str):
        raise ValueError("op=generate 的 plan 必须是观测计划 JSON 路径")
    specs = load_plan(plan) if plan else []
    # 抽头字节上限：不给就用协议声明的默认上限（64 MiB）。这不是把缺失折叠成数值
    # （PY-6 禁的是把「没有读数」折成 0），而是执行资源预算的默认值。
    max_capture_bytes = int(req.get("max_capture_bytes") or 64 * 1024 * 1024)
    out: List[Dict[str, Any]] = []
    send = out.append if emit_observation is None else emit_observation
    device = str(req.get("device") or session.device or "cpu")
    if req.get("device") is not None and not same_execution_device(device, str(session.device)):
        raise ValueError("请求 device=%s 与 worker 实际 device=%s 不一致" % (device, session.device))
    effective_device = "cpu" if device == "auto" else device
    cost = ExecutionCost(device=session.device,
                         dtype=str(req.get("dtype") or manifest.get("dtype") or ""),
                         seed=optional_int(req.get("seed"), "seed"),
                         model_digest=str(manifest.get("weight_hash") or ""),
                         ir_docs=[], ir_root_dir=str(req.get("ir_root") or ""))
    session_obj = GenerationSession(model, manifest, specs, callback=lambda event: send(_observation_row(event)),
                                    max_bytes=int(max_capture_bytes))
    try:
        import torch
        tensor = torch.tensor([ids], dtype=torch.long, device=effective_device)
        if not same_execution_device(str(tensor.device), effective_device):
            raise ValueError("执行 device=%s 与请求 device=%s 不一致" % (tensor.device, device))
        with torch.no_grad():
            result = session_obj.generate(input_ids=tensor, max_new_tokens=max_new,
                                          eos_token_id=req.get("eos_token_id"),
                                          use_cache=use_cache, keep_scores=False)
        counters = ("prefill_calls", "decode_calls", "full_prefix_recompute_calls")
        meta = getattr(result, "metadata", {}) or {}
        if all(key in meta for key in counters):
            cost.counted_forward(sum(meta[key] for key in counters))
            count_scope = "model_forwards"
        else:
            cost.counted_forward(1)
            count_scope = "opaque_generate_call"
    finally:
        session_obj.close()

    phase_entries = list(getattr(result, "phase", []) or [])
    for entry in phase_entries:
        out.append({"observe": _phase_row(entry)})
    if not phase_entries:
        out.append({"observe": {"node": "generation.phase", "status": "missing",
                                "reason": ("generation path is opaque; prefill/decode phases "
                                           "are not observable")}})
    cache = dict(getattr(result, "cache", {}) or {})
    if cache:
        out.append({"observe": _cache_row(cache)})
    generated = _sequence_tokens(result, ids, max_new)
    out.append({"observe": {"node": "generation.sequence", "status": "ok",
                            "value": generated, "unit": "token",
                            "sample_count": len(generated),
                            "meta": {"n_new_tokens": len(generated) - len(ids),
                                     "max_new_tokens": max_new,
                                     "cache_supported": bool(cache.get("supported")),
                                     "decode_steps": cache.get("decode_steps"),
                                     "cache_len": cache.get("final_len")}}})
    receipt = cost.receipt(extra={"op": "generate",
                                  "generation_mode": (getattr(result, "metadata", {}) or {}).get("mode")})
    out.append({"done": {"n_rows": 1, "n_skipped": 0, "n_errors": 0,
                         "elapsed_sec": round(receipt["elapsed_sec"], 3),
                         "peak_alloc_gib": receipt["peak_alloc_gib"],
                         "ir_digest": receipt["ir_digest"], "ir_missing": receipt["ir_missing"],
                         "model_digest": receipt["model_digest"], "device": receipt["device"],
                         "dtype": receipt["dtype"], "seed": receipt["seed"],
                         "hits": receipt["hits"], "n_forward": receipt["n_forward"], "n_forward_scope": count_scope,
                         "level": "l1",
                         "n_new_tokens": len(generated) - len(ids),
                         "prefill_len": cache.get("prefill_len"),
                         "decode_steps": cache.get("decode_steps"),
                         "cache_supported": bool(cache.get("supported")),
                         "cache_len": cache.get("final_len"),
                         "cache_consistent": cache.get("consistent"),
                         "phase_count": len(phase_entries),
                         "generation_mode": receipt.get("generation_mode")}})
    return out

# --------------------------------------------------------------------------- 诊断（归这条 op 自己）
def hint_of(req: Dict[str, Any]) -> str:
    return ("检查 model 能否装载、input_ids 是否为非空整数数组、max_new_tokens 是否为正整数；"
            "生成期间的 token 与节点读数按 observe 行上报")
