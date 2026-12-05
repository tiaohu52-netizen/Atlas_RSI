"""worker_op_probe -- ``op=probe``：跑角色化探针，交 **L1 读数** + IR 引用 + 执行收据。

设计 §3.2 PY-1：探针现在自己就只交张量（logits / 激活 / 投影 / 权重抽样 / 计数），
所以本 op 只做「请求 ⇒ 行 ⇒ 批次 ⇒ 探针 ⇒ 线格式」，**不再跨行求均值**
（原来 ``jobs.Aggregator`` 的 mean_over_rows 是 Python 侧的 L2 折叠 ⇒ 移除）。
多行请求每行一条读数，key 带 ``@r<i>``；单行请求保持原 key。

**IR 引用**：bundle 的 meta 里带这条读数的推导归属（``ir_doc`` / ``ir_formula`` /
``needs_formula``），done 行带 IR 文档摘要 —— 读数和「谁来算这条量」一起出门，
下游不可能再把没算的量当成算过的量。
"""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, Dict, List

from worker_inputs import (batch_sample_identity, optional_int, reject_unsupported_primitives)
from worker_protocol import MAX_ROW_ERRORS, bundle_to_protocol, now
from worker_receipts import ExecutionCost

def ir_docs_for(probe: str, root: str = "") -> Dict[str, Any]:
    """这个探针族的读数由哪些 IR 文档接续 —— 登记表是数据（`ir/ir_docs_by_probe.json`）。

    没登记 / 登记表不在 ⇒ `missing` 非空：**不**当成「这条读数没有后续推导」，
    它随收据一起出去（`ir_docs_missing`），下游看得见缺了什么。
    """
    from worker_receipts import ir_docs_for_probe

    return ir_docs_for_probe(probe, root)


operation_description = "在已装载模型上跑一个角色化探针族，逐行交出 L1 张量读数（logits、激活、投影、权重抽样、计数）以及这份读数的 IR 推导引用。"
operation_when_not = "它只交 L1 张量、不跨行求均值，也不算 NLL、熵这类派生量：模型缺该探针角色直接报错，所有行都没产出读数也报错（其余行仍以 error 行交回）；condition 探针只支持单行请求。"

operation_required = ["model", "probe"]
operation_goals = [
   "跑角色化探针并交 L1 张量读数与 IR 引用", "探针族逐行读数", "run a role probe family and return L1 tensor readings",
   "probe readings with IR derivation references", "角色化探针读数"]
operation_port_gap = "The probe family selects the emitted bundles. Optional forward_observe can also persist selected tensors."


def op_probe(session: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    """跑一个探针（PROTOCOL §1.1）⇒ 一串协议行（读数 bundle…，最后 done 或 error）。"""
    reject_unsupported_primitives(req)
    spec = str(req.get("model") or "")
    if not spec:
        raise ValueError("请求缺 model")
    probe = str(req.get("probe") or "")
    if not probe:
        raise ValueError("op=probe 必须给 probe（协议 §1.1：%s）" % ", ".join(session.probe_names()))
    rowset = str(req.get("rowset") or session.args.rowset or "?")
    cut = optional_int(req.get("cut") if req.get("cut") is not None else session.args.cut, "cut")
    want_rows = [str(r) for r in (req.get("rows") or [])]
    adapter = str(req.get("adapter") or "")
    extra = session.probe_extra(req)

    rs = session.row_source(rowset)
    rows = [dict(row) for row in session.select_rows(rs, want_rows)]
    conditions = None
    if probe == "condition":
        if len(rows) != 1:
            raise ValueError("probe=condition 只支持单行请求")
        conditions = session.condition_cache(req, session.device)

    loaded = session.load(spec, adapter=adapter)
    manifest = loaded.manifest or {}

    # 探针在不在这个模型上，是**先验**问题：不在就别跑（跑出来也是空的）。
    reg = session.registry_for(probe)
    unavailable = [k for k, p in reg.probes.items() if not p.available(manifest)]
    if unavailable:
        raise ValueError("探针 %s 在模型 %r 上不可用（缺角色：%s；模型的角色表见 declaration.json）"
                         % (probe, spec, ", ".join(sorted(unavailable))))

    from atlas_runtime.batching import BatchBuilder
    from atlas_runtime.probes.base import ProbeContext

    tokenizer = session.load_tokenizer(rs)
    template = session.load_template(rs)
    bb = BatchBuilder(tokenizer, template=template, rowset=rowset, device=session.device,
                      seg_names=session.seg_names({}))
    script = session.script_line(req)
    ir_ref = ir_docs_for(probe, str(req.get("ir_root") or ""))
    ir_docs = list(ir_ref["docs"])
    cost = ExecutionCost(device=session.device, dtype="float32",
                         seed=optional_int(req.get("seed"), "seed"),
                         model_digest=str(manifest.get("weight_hash") or ""),
                         ir_docs=ir_docs, ir_root_dir=str(req.get("ir_root") or ""))

    out: List[Dict[str, Any]] = []
    row_errors: List[Dict[str, Any]] = []
    n_rows_used = 0
    attachment, attached_row, attached_visit = None, None, None
    if "forward_observe" in req:
        from atlas_runtime.forward_observe import AttachedObservation

        specification = req["forward_observe"]
        if not isinstance(specification, dict):
            raise ValueError("forward_observe must be an object")
        attached_row = specification.get("row", 0 if len(rows) == 1 else None)
        attached_visit = specification.get("forward_visit", 1)
        if type(attached_row) is not int or not 0 <= attached_row < len(rows):
            raise ValueError("forward_observe.row must select one existing probe row")
        if type(attached_visit) is not int or attached_visit < 1:
            raise ValueError("forward_observe.forward_visit must be positive")
        attachment = AttachedObservation(loaded.model, {k: v for k, v in specification.items()
                                                        if k not in {"row", "forward_visit"}})
    observed_row = None
    for row_index, row in enumerate(rows):
        try:
            bb.seg_names = session.seg_names(row)
            batch = bb.build(row, cut=cut, extra=extra)
        except Exception as exc:
            row_errors.append({"id": row.get("id"), "message": "%s: %s" % (type(exc).__name__, exc)})
            continue
        sample = batch_sample_identity(batch, row_index)
        condition_samples: Dict[str, Any] = {}
        ctx = ProbeContext(loaded.model, manifest, batch, device=session.device,
                           snapshot_id=session.args.snapshot_id, script=script,
                           model_hash=str(manifest.get("weight_hash") or ""))
        if conditions is not None:
            ctx.cache["conditions"] = conditions
            for name, condition in conditions.items():
                effective = SimpleNamespace(
                    input_ids=condition["input_ids"], target_ids=condition["target_ids"],
                    positions=condition.get("positions", batch.positions),
                    seg_ids=condition.get("seg_ids", batch.seg_ids), seg_names=batch.seg_names)
                condition_samples[name] = batch_sample_identity(effective, row_index)
        try:
            observing = attachment.watch(attached_visit) if row_index == attached_row else nullcontext()
            with observing:
                bundles = reg.run(ctx, only=list(reg.probes))
            cost.counted_forward(1)
        except Exception as exc:
            row_errors.append({"id": row.get("id"), "message": "%s: %s" % (type(exc).__name__, exc)})
            continue
        if not bundles:
            row_errors.append({"id": row.get("id"),
                               "message": "探针在该行没有产出任何读数（没有数据 ⇒ 不产出 bundle，"
                                          "但也不许用空数组冒充『没这个量』）"})
            continue
        if row_index == attached_row:
            observed_row = sample
        n_rows_used += 1
        suffix = "" if len(rows) == 1 else "@r%d" % row_index
        for b in bundles:
            cal = dict(b.caliber.to_dict())
            cal["extra"] = dict(cal.get("extra") or {})
            # dtype 以**读数自己**记的那个为准；探针没记就现取数组的 dtype（不猜 float32）。
            src_dtype = str(cal["extra"].get("source_dtype") or "")
            if not src_dtype:
                import numpy as np

                src_dtype = str(np.asarray(b.value).dtype)
            receipt = cost.receipt(extra={"op": "probe", "probe": probe,
                                          "row_index": row_index, "dtype": src_dtype,
                                          "ir_docs": list(ir_docs),
                                          "ir_docs_missing": list(ir_ref["missing"]),
                                          "sample": dict(sample),
                                          "samples_by_condition": dict(condition_samples)})
            cal["extra"].update({"level": "l1", "row_index": row_index,
                                 "token_sha256": sample["token_sha256"],
                                 "ir_docs": list(ir_docs),
                                 "ir_docs_missing": list(ir_ref["missing"]),
                                 "source_dtype": src_dtype,
                                 "batch_identity": "sha256:atlas-probe-batch-json-v1",
                                 "sample_identity": "sha256:atlas-token-ids-json-v1"})
            if not cal.get("estimator") or cal.get("estimator") == "?":
                cal["estimator"] = "atlas_runtime.probes.%s" % probe
            if not cal.get("rowset") or cal.get("rowset") == "?":
                cal["rowset"] = rowset
            if suffix:
                b.key = "%s%s" % (b.key, suffix)
            b.meta.setdefault("ir_doc", list(ir_docs))
            b.meta["row_index"] = row_index
            b.meta["sample_id"] = batch.sample_id
            out.append({"bundle": bundle_to_protocol(
                b, src_dtype=src_dtype,
                caliber=cal,
                provenance={"artifact": session.args.snapshot_id or rs.rows_path,
                            "script": script,
                            "model_hash": str(manifest.get("weight_hash") or ""),
                            "snapshot_id": session.args.snapshot_id, "created": now()},
                receipt=receipt)})

    for err in row_errors[:MAX_ROW_ERRORS]:
        out.append({"error": {"type": "RowError", "message": str(err.get("message") or ""),
                              "where": "probe %s / row %s" % (probe, err.get("id")),
                              "hint": "这一行没跑出来；其它行的读数仍有效"}})
    if len(row_errors) > MAX_ROW_ERRORS:
        out.append({"error": {"type": "RowError",
                              "message": "另有 %d 行失败（明细已截断）" % (len(row_errors) - MAX_ROW_ERRORS),
                              "where": "probe %s" % probe, "hint": "看 stderr 的完整日志"}})
    if n_rows_used == 0:
        raise ValueError("探针 %s 在 %d 行上没有产出任何读数（%s）"
                         % (probe, len(rows), row_errors[0]["message"] if row_errors else "无产出"))

    receipt_done = cost.receipt()
    out.append({"done": {"n_rows": int(n_rows_used), "n_skipped": 0,
                         "n_errors": int(len(row_errors)),
                         "ir_digest": receipt_done["ir_digest"],
                         "ir_missing": receipt_done["ir_missing"],
                         "ir_docs": list(ir_docs),
                         "ir_docs_missing": list(ir_ref["missing"]),
                         "model_digest": receipt_done["model_digest"],
                         "device": receipt_done["device"], "dtype": receipt_done["dtype"],
                         "seed": receipt_done["seed"], "hits": receipt_done["hits"],
                         "n_forward": receipt_done["n_forward"],
                         "elapsed_sec": round(receipt_done["elapsed_sec"], 3),
                         "peak_alloc_gib": receipt_done["peak_alloc_gib"],
                         "level": "l1", "aggregation": "none_readings_per_row"}})
    if attachment is not None:
        observation = (attachment.report() if observed_row is not None else
                       {"status": "missing", "reason": "the selected probe row failed",
                        "model_forward_calls": attachment.forwards})
        observation["row"] = observed_row or {"row_index": attached_row}
        observation["forward_visit"] = attached_visit
        observation["probe_row_model_forward_calls"] = attachment.watched_calls
        if observed_row is not None and attachment.watch_error is not None:
            observation.update(status="needs_backend", reason=attachment.watch_error)
        elif observed_row is not None and attachment.forwards == 0:
            observation.update(status="missing", reason="the selected probe root call did not occur")
        out[-1]["done"]["output"] = {"schema": "application/json", "value": observation}
    return out

# --------------------------------------------------------------------------- 诊断（归这条 op 自己）
def where_of(req: Dict[str, Any]) -> str:
    """错误发生在哪个探针 / 哪个模型（PROTOCOL §1.2 的 error.where）。"""
    return "probe %s / %s" % (req.get("probe") or "?", req.get("model") or "?")


def hint_of(req: Dict[str, Any]) -> str:
    """怎么修：探针的输入是行集 + 模型，最容易错的是两者不同一套分词器。"""
    return ("检查 model spec 能不能装载、行集路径对不对、行集与分词器是否同一套"
            "（行集换了 tokenizer 必须重排）")
