"""worker_op_measure -- ``op=measure``：按观测计划交 **L1 读数** + IR 引用 + 执行收据。

设计 §3.2 PY-1：执行器（``atlas_runtime.measure``）过去在 Python 里把激活算成 RMS /
熵 / 有效秩 / NLL / 命中率；现在执行器只交张量，本 op 也只把这些张量按通路落 bundle，
并写明「这条量的 L2 推导在哪份 IR 文档、哪条公式上」（或还缺哪条公式）。

**没有任何跨行平均**：多行请求 ⇒ 每行一条读数 bundle（key 带 ``@r<i>``），
把行混成一个均值就是把 L2 折叠回 Python（PY-1）。
"""
from __future__ import annotations

from typing import Any, Dict, List

from worker_inputs import (MEASURE_DEFAULT_ESTIMATOR, cut_ids, int_ids, layer_index,
                           load_measure_plan, measure_qty_meta, measure_rows_from_ids,
                           optional_int, reject_unsupported_primitives)
from worker_protocol import MAX_ROW_ERRORS, digest_json, now, plain_bundle
from worker_receipts import ExecutionCost

#: 这条 op 的 L2 推导所在 IR 文档（相对工作区 `ir/`）。
IR_DOC = "ir/probe_measure_estimators.json"


def reading_unit(reading: str) -> str:
    """读数名的单位（在函数里构造：模块级 dict 会被读成算子名单，PY-4）。"""
    # target 是**词表下标**（next-token id），不是计数：公式 `nll(logits, target)` 的
    # target 端口类型是 `index[pos]`，单位写错会被类型闸直接拒（不同单位不做隐式换算）。
    units = {"logits": "scalar", "activations": "scalar", "target": "index"}
    return units.get(reading, "scalar")


operation_description = "按观测计划交付 L1 读数、IR 引用与执行收据。"
operation_when_not = "它只给读数：mean NLL 之类的单一读数不能当结论，裁定需要参照与校准。"

operation_required = ["model"]
operation_goals = [
   "按观测计划交出 L1 张量读数与 IR 引用", "按计划测量读数", "measure L1 tensor readings from an observation plan",
   "per row measurement readings with IR references", "按计划的 L1 读数"]
operation_port_gap = "The plan controls a reading stream. Optional forward_observe adds a projection result and can persist tensors."


def op_measure(session: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    """按计划取量 ⇒ 一串协议行（读数 bundle + 收据 done）。"""
    reject_unsupported_primitives(req)
    spec = str(req.get("model") or "")
    if not spec:
        raise ValueError("请求缺 model")
    items, dropped, plan_src = load_measure_plan(req)
    cut = optional_int(req.get("cut") if req.get("cut") is not None else session.args.cut, "cut")
    ids_list, rowset = session.measure_inputs(req)
    qty_meta = measure_qty_meta(items)
    # 调用序号（同一条通路在一次前向里跑了多次时选第几次）是这条读数的观测条件：
    # 比较层的 `invocation` 面只认产物里记下来的值。计划没给 ⇒ 这次是**唯一**一次，
    # 写下 null（Rust 侧解成 `{"selection": "unique"}`），不留空——留空会让比较停在
    # undetermined，那是把已知的观测条件当成未知。
    invocation_by = {(str(item.get("quantity") or ""), str(item.get("pathway_id") or "")):
                     item.get("invocation") for item in items}
    try:
        import torch
    except Exception as exc:
        raise RuntimeError("op=measure 需要 torch（模型前向与 token 张量都靠它）：%s" % exc) from exc

    loaded = session.load(spec, adapter=str(req.get("adapter") or ""))
    model = getattr(loaded, "model", None)
    if model is None:
        raise ValueError("适配器没有返回模型：%s" % spec)
    manifest = getattr(loaded, "manifest", {}) or {}
    # 合成面（stdlib synth / open-family surface）是声明过的属性，不按模型名判断。
    # 它的 reference/uncertainty 记 External：只说明来源是合成夹具，不伪造数值。
    synthetic_surface = bool(
        manifest.get("synthetic")
        or (manifest.get("provenance") or {}).get("synthetic")
    )
    synthetic_ref = (
        {"kind": "external", "source": "synthetic:%s" % spec,
         "meta": {"synthetic": True}}
        if synthetic_surface else None
    )
    synthetic_unc = (
        {"kind": "external", "source": "synthetic:%s" % spec,
         "meta": {"synthetic": True}}
        if synthetic_surface else None
    )
    from atlas_runtime import measure as executor

    cost = ExecutionCost(device=session.device, dtype=executor.EXECUTOR_VALUE_DTYPE,
                         seed=optional_int(req.get("seed"), "seed"),
                         model_digest=str(manifest.get("weight_hash") or ""),
                         ir_docs=[IR_DOC], ir_root_dir=str(req.get("ir_root") or ""))

    # 读数按 (量, 通路, 行) 保留：合并成均值就是 Python 侧的 L2（PY-1）。
    readings: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    missing: List[Dict[str, Any]] = []
    row_errors: List[Dict[str, Any]] = []
    seen_missing = set()
    n_rows = 0
    attachment, attached_row = None, None
    if "forward_observe" in req:
        from atlas_runtime.forward_observe import AttachedObservation

        specification = req["forward_observe"]
        if not isinstance(specification, dict):
            raise ValueError("forward_observe must be an object")
        attached_row = specification.get("row", 0 if len(ids_list) == 1 else None)
        if type(attached_row) is not int or not 0 <= attached_row < len(ids_list):
            raise ValueError("forward_observe.row must select one existing measurement row")
        attachment = AttachedObservation(model, {key: value for key, value in specification.items() if key != "row"})
    observed_row = None
    for idx, ids in enumerate(ids_list):
        row_digest = digest_json(list(ids))
        tensor = torch.tensor([list(ids)], dtype=torch.long)
        if session.device not in ("", "cpu"):
            tensor = tensor.to(session.device)
        try:
            options = {"forward_call": attachment.run} if idx == attached_row else {}
            vals, miss = executor.run_plan(model, tensor, items, eval_pos=req.get("eval_pos"), **options)
            cost.counted_forward(1)
        except Exception as exc:
            row_errors.append({"row": idx, "message": "%s: %s" % (type(exc).__name__, exc)})
            continue
        if idx == attached_row:
            observed_row = {"index": idx, "token_sha256": row_digest}
        n_rows += 1
        for qty, per_path in (vals or {}).items():
            for pid, reading in (per_path or {}).items():
                readings.setdefault(str(qty), {}).setdefault(str(pid), []).append(
                    {"index": idx, "token_sha256": row_digest, "reading": reading})
        for m in miss or []:
            key = (str(m.get("quantity") or ""), str(m.get("path") or ""), str(m.get("reason") or ""))
            if key in seen_missing:
                continue
            seen_missing.add(key)
            missing.append({"quantity": key[0] or "?", "path": key[1],
                            "reason": key[2] or "取不到（执行器没有给原因）"})

    out: List[Dict[str, Any]] = []
    for err in row_errors[:MAX_ROW_ERRORS]:
        out.append({"error": {"type": "RowError", "message": err["message"],
                              "where": "measure %s / row %d" % (spec, err["row"]),
                              "hint": "这一行没跑出来；其它行的读数仍有效，n_rows 已扣掉它"}})
    if len(row_errors) > MAX_ROW_ERRORS:
        out.append({"error": {"type": "RowError",
                              "message": "另有 %d 行失败（明细已截断）" % (len(row_errors) - MAX_ROW_ERRORS),
                              "where": "measure %s" % spec, "hint": "看 stderr 的完整日志"}})
    for m in missing[:MAX_ROW_ERRORS]:
        out.append({"error": {"type": "Missing", "message": m["reason"],
                              "where": "measure %s / %s (%s)" % (m["quantity"], m["path"] or "?", spec),
                              "hint": "该通路这次没有可用读数；不补零、不猜，也不产出空 bundle"}})
    if len(missing) > MAX_ROW_ERRORS:
        out.append({"error": {"type": "Missing",
                              "message": "另有 %d 项取不到（明细已截断）" % (len(missing) - MAX_ROW_ERRORS),
                              "where": "measure %s" % spec, "hint": "计划项与原因见 plan / 完整 stderr"}})
    for item in dropped[:MAX_ROW_ERRORS]:
        out.append({"error": {"type": "Dropped", "message": "计划项被预算截断，未执行",
                              "where": "measure %s / %s" % (item.get("quantity") or "?",
                                                            item.get("path") or "?"),
                              "hint": "截断必须看得见；提高预算后重跑"}})
    if len(dropped) > MAX_ROW_ERRORS:
        out.append({"error": {"type": "Dropped",
                              "message": "另有 %d 项被预算截断（明细已截断）" % (len(dropped) - MAX_ROW_ERRORS),
                              "where": "measure %s" % spec, "hint": "看 plan.dropped"}})

    script = session.script_line(req)
    receipt_done = cost.receipt()
    for qty in sorted(readings):
        per_path = readings[qty]
        meta = qty_meta.get(qty) or {}
        for pid in sorted(per_path, key=lambda p: (layer_index(p), p)):
            entries = per_path[pid]
            for entry in entries:
                reading = entry["reading"]
                row_suffix = "" if len(per_path[pid]) == 1 else "@r%d" % int(entry["index"])
                receipt = cost.receipt(extra={"op": "measure", "row_index": int(entry["index"]),
                                              "pathway": pid,
                                              "sample_token_sha256": entry["token_sha256"]})
                for name, arr in sorted((reading.get("readings") or {}).items()):
                    axes = {"position": {"name": "position",
                                         "labels": list(range(int(arr.shape[0])))}}
                    if arr.ndim > 1:
                        axes["feature"] = {"name": "feature",
                                           "labels": list(range(int(arr.shape[-1])))}
                    out.append({"bundle": plain_bundle(
                        "measure.%s.%s%s" % (qty, name, row_suffix), arr,
                        kind="vector" if int(arr.ndim) == 1 else "matrix",
                        unit=reading_unit(name),
                        axes=axes,
                        meta={"meaning": "通路 %s 的原始读数（执行器读出，未重算）" % pid,
                              "primary_axis": "position", "pathway": pid,
                              "row_index": int(entry["index"]),
                              "reading": name,
                              "ir_level": "l1", "ir_doc": IR_DOC,
                              # L2 只能由 IR 保障器生成并求值；这里只是 L1 输入，
                              # 不是任何派生量的来源（PY-1）。
                              "derived_by": "atlas ir derive",
                              "ir_formula": reading.get("ir_formula") or "",
                              "ir_inputs": reading.get("ir_inputs") or "",
                              "needs_formula": reading.get("needs_formula") or ""},
                        caliber={"estimator": meta.get("estimator") or MEASURE_DEFAULT_ESTIMATOR,
                                 "rowset": rowset, "n": int(arr.shape[0]),
                                 "aggregation": "none", "scope": meta.get("scope") or "n/a",
                                 "extra": {"level": "l1", "plan": plan_src, "model": spec,
                                           # 这条读数**观测的是哪个量**：bundle key 里还带着
                                           # 读数名与行号（logits / @r0），量名要单独声明，
                                           # 否则多输入折叠（logits + target）在比较层的
                                           # `quantity` 面会被判成冲突。
                                           "quantity": qty,
                                           "device": session.device,
                                           "source_dtype": executor.EXECUTOR_VALUE_DTYPE,
                                           "computes": meta.get("computes"),
                                           "read": reading.get("read"),
                                           "ir_formula": reading.get("ir_formula") or "",
                                           "ir_inputs": reading.get("ir_inputs") or "",
                                           "needs_formula": reading.get("needs_formula") or "",
                                           "cut_tokens": cut, "eval_pos": req.get("eval_pos"),
                                           "token_sha256": entry["token_sha256"],
                                           # 逐行样本成员：比较层（`atlas compute compare` 的
                                           # `samples` 面）只能读 samples_per_pathway，缺了它
                                           # 这一面没有事实 ⇒ 停在 undetermined。
                                           "samples_per_pathway": {
                                               pid: [{"index": int(entry["index"]),
                                                      "token_sha256": entry["token_sha256"]}]},
                                           # 调用序号进观测口径：计划没给是 null（唯一一次），给了就是第几次。
                                           "invocation_per_pathway": {pid: invocation_by.get((qty, pid))},
                                           "sample_identity": "sha256:atlas-token-ids-json-v1"}},
                        provenance={"artifact": spec, "script": script,
                                    "model_hash": str(manifest.get("weight_hash") or ""),
                                    "snapshot_id": session.args.snapshot_id, "created": now()},
                        src_dtype="float32", level="l1", receipt=receipt,
                        reference=synthetic_ref, uncertainty=synthetic_unc)})
    out.append({"done": {"n_rows": int(n_rows), "n_skipped": int(len(dropped)),
                         "n_errors": int(len(row_errors) + len(missing)),
                         "ir_digest": cost.ir["docs"], "ir_missing": cost.ir["missing"],
                         "model_digest": str(manifest.get("weight_hash") or ""),
                         "device": session.device, "dtype": executor.EXECUTOR_VALUE_DTYPE,
                         "seed": cost.seed, "hits": {}, "n_forward": cost.n_forward,
                         "elapsed_sec": round(receipt_done["elapsed_sec"], 3),
                         "peak_alloc_gib": receipt_done["peak_alloc_gib"],
                         "level": "l1"}})
    if attachment is not None:
        observation = (attachment.report() if observed_row is not None else
                       {"status": "missing", "reason": "the selected measurement row failed",
                        "model_forward_calls": attachment.forwards})
        observation["row"] = observed_row or {"index": attached_row}
        out[-1]["done"]["output"] = {"schema": "application/json", "value": observation}
    return out

# --------------------------------------------------------------------------- 诊断（归这条 op 自己）
def _plan_where(plan: Any) -> str:
    if isinstance(plan, str):
        return plan
    if isinstance(plan, dict):
        return "plan.items"
    if isinstance(plan, list):
        return "plan[]"
    return "plan（缺失）"


def where_of(req: Dict[str, Any]) -> str:
    """错误发生在哪个模型 / 哪份计划（PROTOCOL §1.2 的 error.where）。"""
    plan = req.get("plan")
    if plan is None:
        plan = req.get("plan_item")
    return "measure %s / %s" % (req.get("model") or "?", _plan_where(plan))


def hint_of(req: Dict[str, Any]) -> str:
    return ("检查 plan 是否是观测计划契约、model 能否装载、"
            "input_ids（或 --rows 行集里的 ids）是否给了；取不到的量会以 Missing 报出")
