"""L1 measurements for explicit multi-expert residual-depth schedules via Atlas."""
import gc
import json
from contextlib import contextmanager
from pathlib import Path
import sys
import time

from worker_protocol import digest_json, now, plain_bundle

operation_description = "按显式的多 expert 残差深度调度跑各臂，拿每臂逐样本的原生 teacher-forced 损失（L1）。"
operation_when_not = "它要求各 expert 的外壳参数逐一相等（equal_shell_parameters），不等就报错；它只给损失读数，不给生成结果，也不做权重更新。"

operation_effect = "write"
operation_goals = [
   "多 expert 残差深度调度的逐臂原生损失", "调度臂损失读数", "measure multi expert residual depth schedule arms",
   "per arm native loss for expert schedules", "多 expert 调度臂损失"]
operation_port_gap = "The operation streams one loss bundle per scheduled arm and writes its evidence and manifest."


@contextmanager
def _maybe_param_edit(arm, experts):
    """Optional deterministic weight-level edit on one expert around the loss
    measurement (backward compatible: no ``param_edit`` field => no edit)."""
    pe_spec = arm.get("param_edit")
    if not pe_spec:
        yield []
        return
    from atlas_runtime.parameter_edit import ParameterEditSpec, apply_parameter_edit
    params = dict(experts[pe_spec["expert"]].named_parameters())
    # value / start 缺席原样透传为 None（ParameterEditSpec 按各 op 校验：zero 不取
    # value，scale/set 对 None 具名报错），不在 worker 层折叠成数值（PY-6）。
    specs = [ParameterEditSpec(parameter=e["parameter"], op=e["op"],
                               value=e.get("value"), start=e.get("start"),
                               stop=(None if e.get("stop") is None else int(e["stop"])))
             for e in pe_spec["edits"]]
    with apply_parameter_edit(params, specs, int(pe_spec["metric_inline_limit"])) as pe:
        yield pe.readings


def op_expert_schedule(session, req):
    import torch
    from atlas_runtime import adapters as AD
    from atlas_runtime.expert_schedule import scheduled_stack
    from atlas_runtime.response_sweep import native_losses

    if "experiment_file" in req:
        if any(k in req for k in ("experts", "cases", "arms")):
            raise ValueError("experiment_file cannot be mixed with inline experiment fields")
        req = json.loads(Path(req["experiment_file"]).read_text())
        if req.get("op") != "expert_schedule":
            raise ValueError("experiment_file must describe op=expert_schedule")
    definitions, cases, arms = req["experts"], req["cases"], req["arms"]
    if not definitions or not cases or not arms:
        raise ValueError("experts, cases and arms must be nonempty")
    for collection in (definitions, cases, arms):
        if len({x["id"] for x in collection}) != len(collection):
            raise ValueError("ids must be unique within experts, cases and arms")
    started = time.monotonic()
    loaded_models, experts, manifests, bridges, bridge_manifests = [], {}, {}, {}, {}
    output = Path(req["evidence_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for definition in definitions:
            adapter = AD.resolve(definition["model"])
            kwargs = adapter.load_kwargs(session.device)
            kwargs.update(definition.get("load_kwargs", {}))
            loaded = adapter.load(definition["model"], device=session.device, **kwargs)
            loaded_models.append(loaded)
            model = loaded.model
            peft_list = list(definition.get("peft_paths") or [])
            if definition.get("peft_path"):
                peft_list.insert(0, definition["peft_path"])
            if peft_list:
                from peft import PeftModel
                for ppath in peft_list:
                    model = PeftModel.from_pretrained(model, ppath).merge_and_unload(safe_merge=True)
                loaded.model = model
            model.eval()
            experts[definition["id"]] = model
            manifests[definition["id"]] = {"base_manifest": loaded.manifest, "definition": definition,
                                            "n_params": sum(p.numel() for p in model.parameters()),
                                            "dtype": str(next(model.parameters()).dtype)}
        # A shared outer shell is only valid for explicitly verified equal surfaces.
        anchor = experts[req["shell_expert"]]
        for name in req["equal_shell_parameters"]:
            ref = anchor.get_parameter(name)
            for expert in experts.values():
                other = expert.get_parameter(name)
                if ref.shape != other.shape or not torch.equal(ref, other):
                    raise ValueError("outer shell parameter differs between experts: " + name)
        bridge_defs = req.get("bridges") or []
        if bridge_defs:
            if len({b["id"] for b in bridge_defs}) != len(bridge_defs):
                raise ValueError("ids must be unique within bridges")
            from atlas_runtime.bridges import resolve_bridge
            anchor_dtype = next(anchor.parameters()).dtype
            for bdef in bridge_defs:
                bmod, bman = resolve_bridge(bdef, device=session.device, dtype=anchor_dtype)
                bridges[bdef["id"]] = bmod
                bridge_manifests[bdef["id"]] = bman
        output.with_suffix(".manifest.json").write_text(json.dumps({"experts": manifests,
            "bridges": bridge_manifests,
            "request_digest": digest_json(req), "equal_shell_parameters_verified": req["equal_shell_parameters"],
            "resident_parameter_count": sum(m["n_params"] for m in manifests.values())
                + sum(int(m["parameter_count"]) for m in bridge_manifests.values()),
            "shared_parameter_storage": False}, ensure_ascii=False, indent=2))
        records = []
        with output.open("w") as handle:
            for index, arm in enumerate(arms):
                arm_started = time.monotonic()
                with _maybe_param_edit(arm, experts) as edit_readings:
                    if "direct_expert" in arm:
                        losses = native_losses(experts[arm["direct_expert"]], cases, session.device, {"use_cache": False})
                        state = {"direct_expert": arm["direct_expert"], "n_forward": len(cases)}
                    else:
                        with scheduled_stack(anchor, experts, req["stack_path"], arm["sequence"],
                                             req["layer_attributes"], arm.get("trace"),
                                             arm.get("attention_state"), bridges=bridges) as state:
                            losses = native_losses(anchor, cases, session.device, {"use_cache": False})
                            expected = len(arm["sequence"]) * len(cases)
                            if state["layer_calls"] != expected:
                                raise RuntimeError("scheduled layer call count does not match request")
                bundle = plain_bundle("expert_schedule.loss." + arm["id"], losses, kind="vector", unit="nats", level="l1",
                    axes={"sample": {"name": "sample", "labels": [c["id"] for c in cases]}},
                    caliber={"estimator": "model.native_causal_loss", "rowset": digest_json(cases), "n": len(cases),
                             "aggregation": "native loss per sample", "scope": "caller labels != -100",
                             "extra": {"param_edits": edit_readings}},
                    meta={"arm": arm, "execution": state, "param_edits": edit_readings,
                          "elapsed_sec": time.monotonic() - arm_started,
                          "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if session.device.startswith("cuda") else None},
                    provenance={"artifact": str(output), "script": "atlas worker op=expert_schedule; request sha256=" + digest_json(req),
                                "model_hash": "", "snapshot_id": session.args.snapshot_id, "created": now(),
                                "experts": definitions, "bridges": bridge_manifests, "request_digest": digest_json(req)})
                record = {"bundle": bundle}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n"); handle.flush()
                records.append(record)
                print("expert_schedule %d/%d %s" % (index + 1, len(arms), arm["id"]), file=sys.stderr, flush=True)
        records.append({"done": {"n_rows": len(cases), "n_errors": 0, "n_skipped": 0,
                                  "n_forward": len(cases) * len(arms), "elapsed_sec": time.monotonic() - started,
                                  "device": session.device, "level": "l1"}})
        return records
    finally:
        for loaded in loaded_models:
            loaded.detach(); loaded.close()
        experts.clear(); bridges.clear(); loaded_models.clear()
        gc.collect()
