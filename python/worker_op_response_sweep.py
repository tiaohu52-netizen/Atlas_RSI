"""Native loss under reversible parameter scaling and residual module repetition.

This explicitly scoped job loads through the Atlas adapter registry, uses caller
load_kwargs and releases the model at job end. It does not enter the small-model
resident cache. All derived metrics are left to Atlas IR/components.
"""
import json
from pathlib import Path
import sys
import time

from worker_protocol import now, plain_bundle, digest_json

operation_description = "在可逆参数缩放与残差模块重复这类干预下逐臂测原生因果损失，每臂一条 NDJSON 证据，另写一份模型清单。"
operation_when_not = "干预按 arm.id 绑定，没真正命中（hits=0）直接报错，不会给一条“等于基线”的假读数；模型用完即释放、不进常驻缓存；它只给逐样本 L1 损失，不做跨样本聚合也不出时延结论。"

operation_effect = "write"
operation_required = ["model", "cases", "arms", "evidence_path"]
operation_goals = [
   "在可逆参数缩放与残差模块重复下测原生损失", "响应扫描", "measure native loss under reversible parameter scaling",
   "response sweep arms with NDJSON evidence", "参数缩放与模块重复响应扫描"]
operation_port_gap = "The worker emits a bundle per arm and writes an NDJSON evidence stream with a separate model manifest."


def op_response_sweep(session, req):
    from atlas_runtime import adapters as AD
    from atlas_runtime.response_sweep import intervention, native_losses

    spec = req["model"]
    cases = req["cases"]
    arms = req["arms"]
    if not cases or not arms or len({c["id"] for c in cases}) != len(cases) or len({a["id"] for a in arms}) != len(arms):
        raise ValueError("require nonempty cases/arms with unique ids")
    adapter = AD.resolve(spec)
    kw = adapter.load_kwargs(session.device)
    kw.update(req.get("load_kwargs", {}))
    started = time.monotonic()
    loaded = adapter.load(spec, device=session.device, **kw)
    output = Path(req["evidence_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    try:
        model = loaded.model
        model.eval()
        metadata = {"manifest": loaded.manifest,
                    "parameters": [{"name": n, "shape": list(p.shape), "numel": p.numel(), "dtype": str(p.dtype)} for n, p in model.named_parameters()],
                    "modules": [{"name": n, "type": type(m).__name__} for n, m in model.named_modules()],
                    "request_digest": digest_json(req)}
        output.with_suffix(".manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
        provenance = {"artifact": spec, "script": session.script_line(req), "created": now(),
                      "model_hash": str(loaded.manifest.get("weight_hash") or ""), "snapshot_id": session.args.snapshot_id,
                      "request_digest": digest_json(req), "evidence_path": str(output)}
        with output.open("w") as handle:
            for index, arm in enumerate(arms):
                arm_start = time.monotonic()
                with intervention(model, arm) as state:
                    losses = native_losses(model, cases, session.device,
                                           {"use_cache": False, **req.get("forward_kwargs", {})})
                    if arm.get("kind", "baseline") != "baseline" and state["hits"] == 0:
                        raise RuntimeError("intervention did not execute: " + arm["id"])
                record = {"bundle": plain_bundle("response_sweep.loss." + arm["id"], losses,
                    kind="vector", unit="nats", level="l1",
                    axes={"sample": {"name": "sample", "labels": [c["id"] for c in cases]}},
                    meta={"arm": arm, "measurement": "model-returned masked causal loss", "execution": state,
                          "elapsed_sec": time.monotonic() - arm_start, "n_forward": len(cases),
                          "dtype": str(next(model.parameters()).dtype),
                          "case_digest": digest_json(cases), "load_kwargs": {k: str(v) for k, v in kw.items()}},
                    caliber={"estimator": "model.native_causal_loss", "rowset": digest_json(cases), "n": len(cases),
                             "aggregation": "native loss per sample", "scope": "caller labels != -100", "extra": {}},
                    provenance=provenance)}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                records.append(record)
                print("response_sweep %d/%d %s" % (index + 1, len(arms), arm["id"]), file=sys.stderr, flush=True)
    finally:
        loaded.detach()
        loaded.close()
    records.append({"done": {"n_rows": len(cases), "n_errors": 0, "n_skipped": 0,
                              "n_forward": len(cases) * len(arms), "elapsed_sec": time.monotonic() - started,
                              "device": session.device, "level": "l1"}})
    return records
