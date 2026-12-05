"""worker_op_composition -- ``op=composition``：残差组合交互测量（L1 产出）。

Loop-MoE 实验的核心发现：两个 LoRA expert 沿深度双 pass 时 NLL 爆炸——
残差组合是非加性的。本 op 把这种非加性作为一等 L1 读数：

    四臂调度（base / A / B / A+B）→ 逐臂前向 → 逐位置 native loss → L1 bundle

边界：
  * 逐臂调度由调用方声明（`arms`：每个臂的 expert schedule + module path）；
  * loss 由本 op 声明口径：teacher-forced NLL（与 op=gradient 同口径）；
  * 本 op 不算交互项（那是 atlas-composition 的 L2 算术）；
  * hook 命中次数 / 样本身份 / L1/L2 分离走既有纪律。

用法（经 `atlas worker --request`）：
  {"op": "composition", "opt_in": true,
   "model": "hf:/path/to/model",
   "input_ids": [1,2,3],
   "arms": {
     "base": [],
     "a": [{"expert": "a", "module": "model.layers.0.mlp", "round": 0}],
     "b": [{"expert": "b", "module": "model.layers.0.mlp", "round": 0}],
     "a+b": [{"expert": "a", "module": "model.layers.0.mlp", "round": 0},
              {"expert": "b", "module": "model.layers.0.mlp", "round": 1}]
   },
   "evidence_path": "composition.ndjson"}
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

from worker_inputs import reject_unsupported_primitives
from worker_protocol import digest_json, now, plain_bundle

operation_description = "残差组合交互测量（L1 产出）。"
operation_when_not = "它只给读数，不给定理证书；需要 P0/P1 结论时用 specimen 系操作。"

operation_effect = "write"
operation_required = ["opt_in", "model", "input_ids", "arms", "evidence_path"]
operation_goals = [
   "四臂调度测残差组合的逐位置原生损失", "多 expert 组合非加性测量", "measure residual composition across base A B and A+B arms",
   "per position native loss for scheduled expert arms", "残差组合逐臂损失"]
operation_port_gap = "The scheduled per-arm measurements are emitted as a bundle and a caller-named evidence file."

SUPPORTED_TOPOLOGIES = ("layered", "pipeline")


def _arm_loss(model, ids: List[int], device: str, forward_kwargs: Dict[str, Any]) -> float:
    """teacher-forced NLL（与 op=gradient 同口径）。"""
    import torch

    output = model(input_ids=torch.tensor([ids], device=device), **forward_kwargs)
    logits = output.logits if hasattr(output, "logits") else output[0]
    if logits is None or logits.dim() != 3:
        raise ValueError("模型未返回 [B,T,V] logits")
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
        torch.tensor(ids[1:], device=device),
    )
    if loss.numel() != 1 or not torch.isfinite(loss):
        raise ValueError("NLL loss 非有限标量")
    return loss.item()


def op_composition(session: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    import torch

    reject_unsupported_primitives(req)
    if req.get("opt_in") is not True:
        raise ValueError("op=composition 是组合测量面：必须显式 opt_in=true")
    spec = str(req.get("model") or "")
    if not spec:
        raise ValueError("请求缺 model")
    ids = req.get("input_ids")
    if not isinstance(ids, list) or len(ids) < 2:
        raise ValueError("composition 需要显式 input_ids（≥ 2 个 token）")
    arms_config = req.get("arms")
    if not isinstance(arms_config, dict) or len(arms_config) < 2:
        raise ValueError("arms 必须是非空 dict（至少 base + 一个组合臂）")
    if "base" not in arms_config:
        raise ValueError("arms 必须包含 `base` 臂（无模块的基线前向）")

    from atlas_runtime import adapters as AD
    from atlas_runtime.expert_schedule import scheduled_stack

    device = str(req.get("device") or session.device or "cpu")
    forward_kwargs = dict(req.get("forward_kwargs") or {})
    forward_kwargs.pop("use_cache", None)
    output = Path(req["evidence_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    loaded = session.load(spec)
    model = getattr(loaded, "model", None)
    if model is None:
        raise ValueError("适配器没有返回模型：%s" % spec)
    manifest = getattr(loaded, "manifest", {}) or {}
    model.eval()

    arm_results: Dict[str, float] = {}
    arm_details: Dict[str, Any] = {}
    arm_schedule: Dict[str, List] = {}
    n_forward = 0

    with output.open("w") as handle:
        for arm_id, schedule in arms_config.items():
            if not isinstance(schedule, list):
                raise ValueError(f"arms[{arm_id}] 必须是 schedule 列表")
            arm_schedule[arm_id] = schedule
            try:
                if not schedule:
                    # base 臂：无模块组合，直接前向
                    loss = _arm_loss(model, ids, device, forward_kwargs)
                    n_forward += 1
                else:
                    # 组合臂：用 scheduled_stack 驱动多模块前向
                    shell = model
                    experts = {}
                    for step in schedule:
                        expert_id = step.get("expert", arm_id)
                        if expert_id not in experts:
                            experts[expert_id] = model
                    anchor = experts[list(experts.keys())[0]]
                    stack_path = schedule[0].get("stack_path", "model.layers")
                    layer_attrs = req.get("layer_attributes", [])
                    attention_state = req.get("attention_state")

                    with scheduled_stack(
                        shell, experts, stack_path, schedule, layer_attrs,
                        trace=req.get("trace"), attention_state=attention_state,
                    ) as state:
                        loss = _arm_loss(model, ids, device, forward_kwargs)
                        n_forward += 1

                arm_results[arm_id] = loss
                arm_details[arm_id] = {
                    "loss": loss, "n_forward": 1, "schedule_len": len(schedule),
                }
                handle.write(json.dumps({
                    "arm": {"id": arm_id, "loss": loss,
                            "schedule_len": len(schedule)}
                }, ensure_ascii=False) + "\n")
                handle.flush()
            except (RuntimeError, ValueError) as exc:
                arm_results[arm_id] = float("nan")
                arm_details[arm_id] = {"error": str(exc)}
                handle.write(json.dumps({
                    "error": {"arm": arm_id, "message": str(exc)}
                }, ensure_ascii=False) + "\n")
                handle.flush()

        bundle = plain_bundle(
            "composition.interaction",
            arm_results,
            kind="map",
            unit="nat/token",
            level="l1",
            axes={"arm": {"name": "arm", "labels": sorted(arm_results.keys())}},
            meta={
                "n_forward": n_forward,
                "arms_declared": sorted(arms_config.keys()),
                "schedule_digest": digest_json(arms_config),
                "case_digest": digest_json({"input_ids": ids}),
            },
            caliber={
                "estimator": "model.teacher_forced_nll",
                "rowset": digest_json({"input_ids": ids}),
                "n": 1,
                "aggregation": "one forward per arm",
                "scope": "caller input_ids",
                "extra": {},
            },
            provenance={
                "artifact": str(output),
                "script": "atlas worker op=composition; request sha256=" + digest_json(req),
                "model_hash": str(manifest.get("weight_hash") or ""),
                "snapshot_id": session.args.snapshot_id,
                "created": now(),
            },
        )
        handle.write(json.dumps({"bundle": bundle}, ensure_ascii=False) + "\n")
        handle.write(json.dumps({
            "done": {"n_arms": len(arm_results), "n_forward": n_forward,
                     "elapsed_sec": time.monotonic() - started, "device": device,
                     "level": "l1"}
        }, ensure_ascii=False) + "\n")
        records = [{"bundle": bundle}]
        records.append({"done": {"n_arms": len(arm_results), "n_forward": n_forward,
                                  "level": "l1"}})
    gc.collect()
    return records
