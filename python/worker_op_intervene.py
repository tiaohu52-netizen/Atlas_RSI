"""worker_op_intervene -- ``op=intervene``：逐臂改写，回该臂读到的 **L1 张量**。

复用的既有资产：``atlas_runtime.intervention``（原语、标定、钩子）与
``atlas_runtime.probes.readout``（现在只交 logits / target / eval_mask）。
本函数**不重算任何量、也不发明原语**：ΔNLL / Δ熵 / 命中率差都是 L2 ⇒
由 IR 文档（``ir/ir_docs_by_probe.json`` 的 ``readout`` 那一行：
``probe_readout_nll.json`` / ``probe_readout_entropy.json`` / ``probe_readout_top1_hit.json`` …）
在 Rust 里按臂求值。**过去**这里出的是 ``intervene.hit`` / ``intervene.nll`` /
``intervene.entropy`` 三条 Python 算好的标量（PY-1 违例）；现在出的是
``intervene.logits``（unit 来自探针）/ ``intervene.target`` / ``intervene.eval_mask``，
臂是 ``arm`` 轴，逐行一条 bundle（多行请求 key 带 ``@r<i>``）。
要 NLL/熵的**调用方**（IR 生产者）把这些 L1 读数填进上面那些文档，或走
``atlas_runtime/ir_eval.py``；worker 内部不做数学。

诚实性约束（PROTOCOL §1.2「错误是数据」+ PY-9）：
  * 一条臂的模块不在模型里 ⇒ 该臂是 **missing**（带原因的 error 行），
    **不**把基线读数抄给它；
  * **命中次数为 0 的改写 = 未执行**：报 ``RewriteNotExecuted``，不返回读数
    （原来只对 InterventionNoop 生效的纪律，现在覆盖全部改写）；
  * 声明的 L1 读数（``read_intervene_request_keys``）探针没产出 ⇒ ``Missing`` 行，
    计入 ``done.n_errors``，该量整体不产出（不补零、不拿别的臂顶上：PY-6）；
  * 钩子一律在 ``finally`` 里移除，失败也不例外；
  * 每条臂的实际命中次数进收据 ``hits``，前向次数进 ``n_forward``。
"""
from __future__ import annotations

from typing import Any, Dict, List

from worker_inputs import (batch_sample_identity, intervention_arms, optional_int,
                           read_intervene_request_keys, reject_unsupported_primitives)
from worker_protocol import MAX_ROW_ERRORS, bundle_to_protocol, now, plain_bundle
from worker_receipts import ExecutionCost, ir_docs_for_probe, not_executed_line, rewrite_execution

#: 干预读数属于哪个探针族 ⇒ 它的 L2 推导登记在 `ir/ir_docs_by_probe.json` 的哪一行。
#: 探针族名是**请求里的东西**（协议 §1.1 的 probe 名），不是模型名字表（PY-5）。
PROBE_FAMILY = "readout"
#: 缺登记表时至少要点名的那一份文档（NLL 的推导）；登记表现在就有它。
FALLBACK_IR_DOCS = ["ir/probe_readout_nll.json"]


def _reading_dtype_name(value) -> str:
    """读数的真实 dtype（进收据：PY-9 的 dtype 必须是**这条读数**的 dtype，不是猜的）。"""
    import numpy as np

    arr = np.asarray(value)
    return {"float32": "float32", "float64": "float64", "int64": "int64"}.get(
        str(arr.dtype), str(arr.dtype))


operation_description = "按臂临时改写模型，交回该臂读到的 L1 张量（logits/target/eval_mask），ΔNLL 等派生量不在 worker 里算。"
operation_when_not = "改写模块不在模型里时该臂只给 missing 错误行而不抄基线；命中次数为 0 的改写报 not_executed 且不给读数；声明的 L1 读数没产出就记 missing 并计入 n_errors，不补零；NLL、熵、命中率要用 IR 文档在 Rust 侧求值。"

operation_effect = "mutate"
operation_required = ["model"]
operation_goals = [
   "逐臂临时改写并交回该臂读到的 L1 张量", "干预臂读数", "run per arm temporary interventions and return L1 readings",
   "intervention arm logits target and eval mask readings", "干预臂 L1 读数"]
operation_port_gap = "Temporary hook interventions produce one reading bundle per measured arm and row."


def op_intervene(session: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    """按 ``primitives`` 逐臂改写 ⇒ 每条**已执行**臂的读数 bundle + 收据。"""
    from atlas_runtime import intervention as IV
    from atlas_runtime.probes.base import ProbeContext
    from atlas_runtime.probes.readout import ReadoutProbe
    from atlas_runtime.worker_probe import BASELINE_ARM

    try:
        import torch
    except Exception as exc:
        raise RuntimeError("op=intervene 需要 torch（前向与钩子都靠它）：%s" % exc) from exc

    spec = str(req.get("model") or "")
    if not spec:
        raise ValueError("请求缺 model")
    probe = str(req.get("probe") or "readout")
    if probe != "readout":
        raise ValueError("op=intervene 的读数口径目前是 readout 探针，收到 %r" % (probe,))
    arms = intervention_arms(req)
    ids_list, rowset = session.measure_inputs(req)
    cut = optional_int(req.get("cut") if req.get("cut") is not None else session.args.cut, "cut")
    seed = optional_int(req.get("seed"), "seed")

    loaded = session.load(spec, adapter=str(req.get("adapter") or ""))
    model = getattr(loaded, "model", None)
    if model is None:
        raise ValueError("适配器没有返回模型：%s" % spec)
    manifest = getattr(loaded, "manifest", {}) or {}
    mods = dict(model.named_modules())
    script = session.script_line(req)
    probe_impl = ReadoutProbe()
    ir_ref = ir_docs_for_probe(PROBE_FAMILY, str(req.get("ir_root") or ""))
    ir_docs = list(ir_ref["docs"]) or list(FALLBACK_IR_DOCS)
    cost = ExecutionCost(device=session.device, dtype="float32", seed=seed,
                         model_digest=str(manifest.get("weight_hash") or ""),
                         ir_docs=ir_docs, ir_root_dir=str(req.get("ir_root") or ""))
    reading_units = read_intervene_request_keys()   # 声明的 L1 读数（缺一个就是缺量）

    for arm in arms:
        target = (arm["spec"] or {}).get("module")
        arm["module"] = mods.get(target) if target else None
        arm["readings"] = {}      # reading -> {row_index: 该臂这一行读到的 bundle}
        arm["samples"] = {}
        arm["missing"] = {}       # reading -> 缺了几行（声明了却没读到）
        arm["rows_used"] = 0
        arm["hook_hits"] = 0
        arm["calibrated"] = False
        arm["failure"] = None

    records: List[Dict[str, Any]] = []

    for arm in arms:
        arm_spec = arm["spec"]
        if arm_spec is None:
            continue                       # 基线：不带改写的同口径前向，本身就是参照
        if arm["module"] is None:
            arm["failure"] = ("Missing", "模块 %r 不在这个模型里（named_modules 里没有这个名字）"
                              % (arm_spec["module"],), "intervene %s" % arm["id"])
            continue
        if IV.needs_calibration(arm_spec):
            try:
                calib_ids = torch.tensor([ids_list[0]], dtype=torch.long)
                if session.device not in ("", "cpu"):
                    calib_ids = calib_ids.to(session.device)
                arm["direction"] = IV.calibration_direction(model, mods, calib_ids, arm_spec)
                arm["calibrated"] = True
                arm["calibration_source"] = "first_eval_row"   # 标定用的是 ids_list[0]
                cost.counted_forward(1)
            except Exception as exc:
                arm["failure"] = ("CalibrationError", "%s: %s" % (type(exc).__name__, exc),
                                  "intervene %s / 标定" % arm["id"])

    for arm in arms:
        arm_spec = arm["spec"]
        if arm["failure"] is not None:
            continue
        direction = arm.get("direction")
        for row_index, ids in enumerate(ids_list):
            handles: List[Any] = []
            hits = [0]

            def counted(*_args: Any) -> None:
                # 同一个计数器既当 pre-hook（module, args）又当 post-hook（module, inputs, output）
                # ⇒ 参数个数按来路不定，只数「响了几次」。
                hits[0] += 1

            where = IV._where(arm_spec) if arm_spec else "output"
            try:
                batch = session.batch_for(ids, rowset, sample_id="row%d" % row_index)
                ctx = ProbeContext(model, manifest, batch, device=session.device,
                                   snapshot_id=session.args.snapshot_id, script=script,
                                   model_hash=str(manifest.get("weight_hash") or ""))
                if arm_spec is not None:
                    module = arm["module"]
                    # 改写钩子与计数钩子都按 where 选路：input ⇒ pre-hook，output ⇒ post-hook。
                    # 先挂改写、后挂计数 ⇒ 计数看到的是**改写之后**的输出。
                    if where == "input":
                        handles.append(module.register_forward_pre_hook(
                            IV.make_pre_hook(arm_spec, direction)))
                        handles.append(module.register_forward_pre_hook(counted))
                    else:
                        handles.append(module.register_forward_hook(
                            IV.make_hook(arm_spec, direction)))
                        handles.append(module.register_forward_hook(counted))
                bundles = probe_impl.collect(ctx)
                cost.counted_forward(1)
            except Exception as exc:
                records.append({"type": "RowError",
                                "message": "%s: %s" % (type(exc).__name__, exc),
                                "where": "intervene %s / row %d" % (arm["id"], row_index),
                                "hint": "这一行没跑出来；其它行的读数仍有效"})
                continue
            finally:
                for handle in handles:
                    handle.remove()
            if arm_spec is not None and hits[0] <= 0:
                arm["hook_hits"] += hits[0]
                arm["failure"] = ("RewriteNotExecuted",
                                  "改写 %r 的命中次数是 0 ⇒ 没有执行；不能把未改写的读数当作改写结果"
                                  % (arm["id"],), "intervene %s" % arm["id"])
                records.append(not_executed_line(arm["id"], hits[0],
                                                 "intervene %s" % arm["id"])["error"])
                break
            arm["hook_hits"] += hits[0]
            arm["rows_used"] += 1
            sample = batch_sample_identity(batch, row_index)
            got = set()
            for b in bundles:
                name = str(b.key).split(".")[-1]
                got.add(name)
                arm["readings"].setdefault(name, {})[row_index] = b
                arm["samples"].setdefault(name, {})[row_index] = dict(sample)
                arm.setdefault("caliber", {})[name] = b.caliber.to_dict()
            # 声明了却没读到的量：**缺量是数据**（FC0 §8-3 的 bug 就是它只出 error 行、
            # 不进 done.n_errors）。不补零、不拿别的臂顶上（PY-6 / PY-1）。
            for name in reading_units:
                if name in got:
                    continue
                arm["missing"][name] = int(arm["missing"].get(name, 0)) + 1
                records.append({"type": "Missing",
                                "message": "探针没有产出 readout.%s（该臂这一行没有这个量）" % name,
                                "where": "intervene %s / row %d" % (arm["id"], row_index),
                                "hint": "缺的量不补零、不猜；它计入 done.n_errors，"
                                       "这个 bundle 也不产出"})

    good_arms = [a for a in arms if a["failure"] is None]
    for arm in arms:
        if arm["failure"] is not None and arm["failure"][0] != "RewriteNotExecuted":
            kind, message, where = arm["failure"]
            records.append({"type": kind, "message": message, "where": where,
                            "hint": "该臂不产出读数，也不从臂轴里冒充一条基线值"})

    prov = {"artifact": spec, "script": script,
            "model_digest": str(manifest.get("weight_hash") or ""),
            "model_hash": str(manifest.get("weight_hash") or ""),
            "snapshot_id": session.args.snapshot_id, "created": now()}
    reading_names = sorted({name for a in good_arms for name in (a["readings"] or {})})
    if not reading_names:
        records.append({"type": "Missing", "message": "所有臂都没有可用读数",
                        "where": "intervene %s" % spec,
                        "hint": "没有数据就不产出这个 bundle（协议 §1.3.6），但也不许静默省略"})

    out: List[Dict[str, Any]] = []
    for record in records[:MAX_ROW_ERRORS]:
        out.append({"error": record})
    if len(records) > MAX_ROW_ERRORS:
        out.append({"error": {"type": records[0]["type"],
                              "message": "另有 %d 条臂/行失败（明细已截断）" % (len(records) - MAX_ROW_ERRORS),
                              "where": "intervene %s" % spec, "hint": "看 stderr 的完整日志"}})

    n_rows_requested = len(ids_list)
    for name in reading_names:
        # 臂轴必须**齐**：有一条已执行的臂没读到这个量 ⇒ 这条读数整体不产出
        # （缺量已经在上面报过并计入 done.n_errors）。少一条臂的「臂轴」会让下游
        # 把不可比的集合当成同一批臂。
        if any(not (a["readings"] or {}).get(name) for a in good_arms):
            continue
        # 同一条读数的形状在各臂之间一致（同一个批次、同一个头）⇒ 沿新的 arm 轴叠起来；
        # 这是**搬运**（stack），不是求平均（PY-1）。
        import numpy as np

        per_arm = [(a["id"], a["readings"].get(name)) for a in good_arms
                   if a["readings"].get(name)]
        labels = [a for a, _ in per_arm]
        by_row = {row: [store[row] for _, store in per_arm if row in store]
                  for row in range(n_rows_requested)}
        for row_index, mats in sorted(by_row.items()):
            if len(labels) != len(mats):
                continue           # 有一臂这一行没读到 ⇒ 这条读数轴不齐，不拿别的臂顶上
            stacked = np.stack([np.asarray(m.value) for m in mats], axis=0)
            suffix = "" if n_rows_requested == 1 else "@r%d" % row_index
            axes = {"arm": {"name": "arm", "labels": list(labels)}}
            axes["position"] = {"name": "position", "labels": list(range(int(stacked.shape[1])))}
            if stacked.ndim > 2:
                axes["vocab"] = {"name": "vocab", "labels": list(range(int(stacked.shape[-1])))}
            source_cal = next((a["caliber"].get(name) for a in good_arms
                               if (a.get("caliber") or {}).get(name)), {}) or {}
            cal = dict(source_cal)
            cal.setdefault("estimator", "atlas_runtime.probes.readout")
            cal["rowset"] = str(cal.get("rowset") or rowset)
            cal["aggregation"] = "none_per_arm_readings"
            cal["n"] = int(stacked.shape[0])
            cal["scope"] = cal.get("scope") or "n/a"
            value_dtype = _reading_dtype_name(stacked)
            receipt = cost.receipt(
                hits={a["id"]: int(a["hook_hits"]) for a in arms if a["spec"] is not None},
                extra={"op": "intervene", "row_index": row_index, "reading": name,
                       "dtype": value_dtype, "reading_axis_labels": list(labels)})
            cal["extra"] = dict(cal.get("extra") or {})
            cal["extra"].update({"level": "l1", "model": spec,
                                 "n_rows_requested": n_rows_requested,
                                 "n_arms": len(arms), "n_arms_emitted": len(labels),
                                 "n_arms_not_executed": sum(1 for a in arms if a["hook_hits"] == 0
                                                             and a["spec"] is not None),
                                 "cut_tokens": cut, "seed": seed,
                                 "device": session.device, "source_dtype": value_dtype,
                                 "ir_docs": list(ir_docs),
                                 "ir_docs_missing": list(ir_ref["missing"]),
                                 "sample_identity": "sha256:atlas-token-ids-json-v1",
                                 "batch_identity": "sha256:atlas-probe-batch-json-v1",
                                 "rows_evaluated": sorted({int(k) for a in good_arms
                                                           for k in (a["samples"].get(name) or {})}),
                                 # 每个臂的样本表**按行号索引**（键写成字符串：过 NDJSON 前后
                                 # 是同一份形状）。求值失败的行**不在**这里出现（PY-6/PY-9）。
                                 "samples_per_arm": {
                                     a["id"]: {str(row): dict(member) for row, member
                                               in (a["samples"].get(name) or {}).items()}
                                     for a in good_arms},
                                 "rewrites": [{"id": a["id"], "spec": a["spec"],
                                               "calibrated": bool(a["calibrated"]),
                                               "calibration_source": a.get("calibration_source"),
                                               "rows_used": int(a["rows_used"]),
                                               "rows_missing_reading": int(
                                                   (a["missing"] or {}).get(name, 0)),
                                               "hook_hits": int(a["hook_hits"]),
                                               "execution": rewrite_execution(a["hook_hits"])
                                               if a["spec"] is not None else "reference"}
                                              for a in arms if a["spec"] is not None]})
            out.append({"bundle": plain_bundle(
                "intervene.%s%s" % (name, suffix), stacked,
                kind="matrix", unit=str(mats[0].unit or "scalar"),
                axes=axes,
                meta={"meaning": "每条改写臂读到的原始张量（基线在第一位）；Δ 与显著性由 IR 求值，"
                                 "本行不折叠",
                      "primary_axis": "arm", "source": "readout.%s" % name,
                      "reading_unit_source": "atlas_runtime.probes.readout",
                      "l2_by_ir": sorted({doc[len("ir/"):].rsplit(".", 1)[0]
                                          for doc in ir_docs if doc.startswith("ir/")}),
                      "ir_level": "l1", "ir_docs": list(ir_docs), "row_index": row_index,
                      "arms": [{"id": a["id"], "spec": a["spec"],
                                "calibrated": bool(a["calibrated"]),
                                "calibration_source": a.get("calibration_source"),
                                "rows_used": int(a["rows_used"]),
                                "hook_hits": int(a["hook_hits"]),
                                "execution": (rewrite_execution(a["hook_hits"])
                                              if a["spec"] is not None else "reference")}
                               for a in arms]},
                caliber=cal, provenance=prov, src_dtype=value_dtype, level="l1",
                receipt=receipt)})

    receipt_done = cost.receipt(
        hits={a["id"]: int(a["hook_hits"]) for a in arms if a["spec"] is not None},
        extra={"op": "intervene", "n_arms": len(arms)})
    out.append({"done": {"n_rows": int(arms[0]["rows_used"]), "n_skipped": 0,
                         "n_errors": int(len(records)),
                         "elapsed_sec": round(receipt_done["elapsed_sec"], 3),
                         "peak_alloc_gib": receipt_done["peak_alloc_gib"],
                         "ir_digest": receipt_done["ir_digest"],
                         "ir_missing": receipt_done["ir_missing"],
                         "ir_docs": list(ir_docs),
                         "model_digest": receipt_done["model_digest"],
                         "device": receipt_done["device"], "dtype": receipt_done["dtype"],
                         "seed": receipt_done["seed"], "hits": receipt_done["hits"],
                         "n_forward": receipt_done["n_forward"], "level": "l1",
                         # 每条臂自己跑了几个**求值行**（失败行不折叠进去）；n_rows 只是基线这条参照臂。
                         "rows_per_arm": {a["id"]: int(a["rows_used"]) for a in arms},
                         "readings_emitted": sorted({str(b["bundle"]["key"].split(".")[-1]
                                                      .split("@")[0])
                                                     for b in out if "bundle" in b})}})
    return out

# --------------------------------------------------------------------------- 诊断（归这条 op 自己）
#: 只有这条 op **声明**自己执行 primitives；其余 op 带非空数组进来一律拒绝（入口不写名字链）。
accepts_primitives = True


def hint_of(req: Dict[str, Any]) -> str:
    return ("检查 primitives 是否为非空臂数组（每臂 module / primitive / slice 必填，"
            "module 名取自请求或模型声明）、input_ids（或行集）是否给了、model 能否装载；"
            "取不到模块或命中次数为 0 的臂会以 Missing / RewriteNotExecuted 报出，不返回读数")
