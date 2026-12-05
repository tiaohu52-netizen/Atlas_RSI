"""worker_op_param_edit -- ``op=param_edit``: deterministic weight-level edits.

Native home for exact parameter interventions (zero / scale / set a named
parameter or a LoRA delta, or a coalition of them) measured as L1 native loss.
Fills the gap left by ``op=intervene`` (activation-level only): the edit is
declared in the request, applied reversibly by ``atlas_runtime.parameter_edit``,
and carried with IR-evaluated precision metrics and before/after digests.

Like ``op=expert_schedule`` this emits per-sample ``model.native_causal_loss``
L1 bundles; the edit-vs-baseline comparison is L2, done by the caller through
the IR. The worker does not compute deltas or significance (PY-1).

Honesty: a missing parameter is an error row (the arm is not emitted, never
back-filled from baseline); every edit is restored and the restoration is
digest-verified by the context manager.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from worker_protocol import digest_json, now, plain_bundle


def _specs_from_arm(arm: Dict[str, Any]):
    from atlas_runtime.parameter_edit import ParameterEditSpec

    specs = []
    for edit in arm.get("edits") or []:
        # value / start 缺席原样透传为 None（按 op 在 ParameterEditSpec 校验层具名报错），
        # 不在 worker 层折叠成数值（PY-6）。
        specs.append(ParameterEditSpec(
            parameter=str(edit["parameter"]), op=str(edit["op"]),
            value=edit.get("value"),
            start=edit.get("start"),
            stop=(None if edit.get("stop") is None else int(edit["stop"]))))
    return specs


operation_description = "确定性的权重级编辑。"
operation_when_not = "需要按目标搜索编辑方向时用 loop_weight_edit 或 live cooperate。"

operation_effect = "write"
operation_goals = [
   "对权重做可逆的确定性改写并逐样本读原生损失", "参数级编辑测量", "apply deterministic parameter edits and measure native loss",
   "reversible weight edit with before and after digests", "确定性权重编辑"]
operation_port_gap = "Accepts an experiment-file path or inline edit arms. The evidence path receives the manifest and streamed readings."


def op_param_edit(session: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    import torch
    from atlas_runtime import adapters as AD
    from atlas_runtime.parameter_edit import apply_parameter_edit
    from atlas_runtime.response_sweep import native_losses

    if "experiment_file" in req:
        if any(k in req for k in ("model", "cases", "arms")):
            raise ValueError("experiment_file cannot be mixed with inline fields")
        req = json.loads(Path(req["experiment_file"]).read_text())
        if req.get("op") != "param_edit":
            raise ValueError("experiment_file must describe op=param_edit")
    spec = str(req.get("model") or "")
    cases, arms = req.get("cases"), req.get("arms")
    if not spec or not cases or not arms:
        raise ValueError("model, cases and arms must be nonempty")
    if len({a["id"] for a in arms}) != len(arms):
        raise ValueError("arm ids must be unique")
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("case ids must be unique")
    metric_inline_limit = req.get("metric_inline_limit")
    if not isinstance(metric_inline_limit, int) or isinstance(metric_inline_limit, bool) or metric_inline_limit <= 0:
        raise ValueError("metric_inline_limit must be a positive integer (caller resource declaration)")

    started = time.monotonic()
    output = Path(req["evidence_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    loaded = None
    try:
        adapter = AD.resolve(spec)
        kwargs = adapter.load_kwargs(session.device)
        kwargs.update(req.get("load_kwargs") or {})
        loaded = adapter.load(spec, device=session.device, **kwargs)
        model = loaded.model
        for ppath in req.get("peft_paths") or []:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, ppath).merge_and_unload(safe_merge=True)
        editable_adapter = req.get("adapter")
        if editable_adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, editable_adapter)
        model.eval()
        loaded.model = model
        params = dict(model.named_parameters())
        manifest = {"base_manifest": loaded.manifest, "n_params": sum(p.numel() for p in model.parameters()),
                    "dtype": str(next(model.parameters()).dtype), "editable_adapter": editable_adapter,
                    "merged_peft_paths": req.get("peft_paths") or []}
        output.with_suffix(".manifest.json").write_text(json.dumps(
            {"model": manifest, "request_digest": digest_json(req)}, ensure_ascii=False, indent=2))

        records: List[Dict[str, Any]] = []
        with output.open("w") as handle:
            for index, arm in enumerate(arms):
                arm_started = time.monotonic()
                specs = _specs_from_arm(arm)
                edit_readings: List[Dict[str, Any]] = []
                failure = None
                try:
                    if specs:
                        with apply_parameter_edit(params, specs, metric_inline_limit, req.get("journal_chunk_bytes")) as pe:
                            losses = native_losses(model, cases, session.device, {"use_cache": False})
                            edit_readings = pe.readings
                    else:
                        losses = native_losses(model, cases, session.device, {"use_cache": False})
                except KeyError as exc:
                    failure = ("Missing", "parameter not in model: %s" % exc, "param_edit %s" % arm["id"])
                except (ValueError, TypeError) as exc:
                    failure = ("InvalidEdit", "%s: %s" % (type(exc).__name__, exc), "param_edit %s" % arm["id"])
                if failure is not None:
                    kind, message, where = failure
                    records.append({"error": {"type": kind, "message": message, "where": where,
                                              "hint": "该臂不产出读数，也不从基线冒充"}})
                    print("param_edit %d/%d %s FAILED %s" % (index + 1, len(arms), arm["id"], kind),
                          file=sys.stderr, flush=True)
                    continue
                bundle = plain_bundle(
                    "param_edit.loss." + arm["id"], losses, kind="vector", unit="nats", level="l1",
                    axes={"sample": {"name": "sample", "labels": [c["id"] for c in cases]}},
                    caliber={"estimator": "model.native_causal_loss", "rowset": digest_json(cases),
                             "n": len(cases), "aggregation": "native loss per sample",
                             "scope": "caller labels != -100",
                             "extra": {"level": "l1", "edits": edit_readings,
                                       "n_edits": len(specs), "metric_inline_limit": metric_inline_limit}},
                    meta={"arm": arm, "edits": edit_readings,
                          "elapsed_sec": time.monotonic() - arm_started,
                          "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()
                          if session.device.startswith("cuda") else None},
                    provenance={"artifact": str(output),
                                "script": "atlas worker op=param_edit; request sha256=" + digest_json(req),
                                "model_hash": str(loaded.manifest.get("weight_hash") or ""),
                                "snapshot_id": session.args.snapshot_id, "created": now(),
                                "request_digest": digest_json(req)})
                record = {"bundle": bundle}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                records.append(record)
                print("param_edit %d/%d %s" % (index + 1, len(arms), arm["id"]), file=sys.stderr, flush=True)
        records.append({"done": {"n_rows": len(cases), "n_errors": sum(1 for r in records if "error" in r),
                                 "n_skipped": 0, "n_forward": len(cases) * len(arms),
                                 "elapsed_sec": time.monotonic() - started,
                                 "device": session.device, "level": "l1"}})
        return records
    finally:
        if loaded is not None:
            loaded.detach()
            loaded.close()
        gc.collect()


def hint_of(req: Dict[str, Any]) -> str:
    return ("检查 arms 是否为非空数组（每臂 id 唯一，edits 为 {parameter, op, value?, start?, stop?} 列表，"
            "op ∈ zero/scale/set，parameter 名取自模型 named_parameters）、cases 是否给了、"
            "metric_inline_limit 是否为正整数、model 能否装载；缺参数的臂以 Missing 报出，不返回读数")
