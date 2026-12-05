"""worker_op_gradient -- ``op=gradient``：L4 梯度采集面（显式 opt-in）。

PROTOCOL/ATLAS 边界：``observe``/``capture`` 在 ``no_grad`` 下运行（L2 不许出现在
backward 面上）；梯度属于 **L4**，必须是调用方显式声明的独立采集面。本 op 因此
要求请求里 ``opt_in: true``，并逐条声明目标模块（``modules`` 是 exact
``named_modules`` 路径名单，不做任何按名字猜架构）。

两种模式（词表见 [`MODES`]；L1/L2 纪律见下）：
  * ``vector``：每 (module, microbatch) 的**梯度向量**（loss 对该模块参数的一阶
    梯度 cat 成一维）→ ``.bin`` 载荷 + sidecar（dtype/shape/digest 与 capture 同
    纪律）。梯度张量是 autograd 的原始输出（L1）；**范数等派生量不在 worker 里
    折**——消费方经 Rust 公式（``l2``/``rms``）离线派生（PY-1）。
  * ``hvp``：调用方声明方向向量载荷（module → 向量），产 Hessian-vector 乘积的
    L1 向量载荷（double backward，``create_graph=False``）。

诚实性约束（与 intervene 同口径）：
  * 模块不在模型里 ⇒ 具名 missing 行，不补零、不猜前缀；
  * 命中 0 次（模块没被前向用到 ⇒ grad 全 None）⇒ ``GradientNotExecuted`` 行，
    不产读数；
  * microbatch 切分由调用方声明（每块最大 token 数；``0``/缺省 = 整行一块，显式
    协议默认），逐块保留 sample 身份；
  * 前向重建（microbatch）会多次 backward——``done.n_forward`` / ``n_backward``
    逐条记账。
"""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

from worker_inputs import optional_int, reject_unsupported_primitives
from worker_protocol import digest_json, now

operation_description = "在显式 opt_in 的 L4 面上采集目标模块的梯度向量或 Hessian 向量积载荷。"
operation_when_not = "必须显式 opt_in=true 才会跑；模块路径必须是 named_modules 里的 exact 路径，缺模块只记 Missing、没参与前向的模块记 GradientNotExecuted，都不补零；它也不在 no_grad 面上跑。"

operation_effect = "mutate"  # The implementation enables requires_grad on resident parameters and writes evidence.
operation_required = ["opt_in", "model", "modules", "evidence_path"]
operation_goals = [
   "采集模块梯度向量或 Hessian 向量积", "梯度与 HVP 载荷采集", "collect module gradient vectors or Hessian vector payloads",
   "L4 gradient collection with explicit opt in", "梯度与 HVP 载荷"]
operation_port_gap = "Gradient and Hessian-vector payloads are written per module and microbatch with separate evidence rows."

#: 模式词表：两个模式不是「算子名表」，是本 op 自己的 API 选择面
#:（PY-4 针对的是 ≥3 条的算子名表 / name-dispatch 链，不是双模式 API）。
MODES = ("vector", "hvp")
#: microbatch 的显式协议默认：``0`` = 整行一块（不是「缺值折 0」）。
WHOLE_ROW_MICROBATCH = 0
VECTOR_DTYPES = ("float32", "float64")


def _microbatches(ids: List[int], size: int) -> List[List[int]]:
    """按 ``microbatch``（每块最大 token 数）切一行；0 / 缺省 = 整行一块。

    切出长度 < 2 的块 ⇒ 具名 ValueError：teacher-forced NLL 需要 ≥1 个 shift 后
    目标，单 token 块的 loss 是「无定义」，不是 NaN。
    """
    if size < 0:
        raise ValueError("microbatch 必须 ≥ 0（0 = 整行一块）")
    if size == 0:
        size = max(len(ids), 1)
    chunks = [ids[i : i + size] for i in range(0, len(ids), size)]
    for chunk in chunks:
        if len(chunk) < 2:
            raise ValueError(
                "microbatch=%d 把长度 %d 的行切出了单 token 块；teacher-forced NLL "
                "对它无定义（调大 microbatch 或交整行）" % (size, len(ids))
            )
    return chunks


def _module_param_map(model, wanted: List[str]) -> Dict[str, Any]:
    """exact named_modules 路径 → (模块, 参数表)；逐条核对，缺一个都记 missing。"""
    modules = dict(model.named_modules())
    found, missing = {}, []
    for name in wanted:
        module = modules.get(name)
        if module is None:
            missing.append(name)
        else:
            params = [p for p in module.parameters(recurse=True) if p.requires_grad]
            if not params:
                raise ValueError(
                    "模块 %s 没有可训练参数（requires_grad 全 False）：梯度采集面没有对象"
                    % name
                )
            found[name] = (module, params)
    return {"found": found, "missing": missing}


def _teacher_forced_nll(model, batch: List[int], device: str, forward_kwargs: Dict[str, Any]):
    """本 op 声明的 loss 口径：teacher-forced NLL（logits[:, :-1] 对 ids[1:]）。"""
    import torch

    model_output = model(
        input_ids=torch.tensor([batch], device=device), **forward_kwargs
    )
    logits = model_output.logits if hasattr(model_output, "logits") else model_output[0]
    if logits is None or logits.dim() != 3:
        raise ValueError("模型未返回 [B,T,V] logits")
    return torch.nn.functional.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
        torch.tensor(batch[1:], device=device),
    )


def _flat_grad_vector(grads, params, device) -> Any:
    import torch

    return torch.cat(
        [
            (g.detach().float().reshape(-1) if g is not None
             else torch.zeros(p.numel(), device=device))
            for g, p in zip(grads, params)
        ]
    )


def _compute_grad_vector(loss, params, device) -> List[float]:
    import torch

    grads = torch.autograd.grad(loss, list(params), allow_unused=True)
    # allow_unused ⇒ 未参与前向的参数 grad=None：这是 GradientNotExecuted 事实，
    # 不折成 0 向量。
    if all(g is None for g in grads):
        raise RuntimeError("GradientNotExecuted")
    return _flat_grad_vector(grads, params, device).tolist()


def _compute_hvp(loss, params, direction_flat: List[float], device) -> List[float]:
    import torch

    grads = torch.autograd.grad(loss, list(params), create_graph=True, allow_unused=True)
    if all(g is None for g in grads):
        raise RuntimeError("GradientNotExecuted")
    flat_grad = _flat_grad_vector(grads, params, device)
    direction = torch.tensor(direction_flat, device=flat_grad.device, dtype=flat_grad.dtype)
    if direction.numel() != flat_grad.numel():
        raise ValueError(
            "方向向量长度 %d 与参数梯度长度 %d 不一致"
            % (direction.numel(), flat_grad.numel())
        )
    product = torch.autograd.grad((flat_grad * direction).sum(), list(params), allow_unused=True)
    if all(g is None for g in product):
        raise RuntimeError("GradientNotExecuted")
    return _flat_grad_vector(product, params, device).tolist()


def _load_direction(request: Dict[str, Any], module_name: str, params) -> List[float]:
    path = (request.get("directions") or {}).get(module_name)
    if not path:
        raise ValueError("mode=hvp 需要给每个目标模块声明方向载荷：%s 缺 directions" % module_name)
    import numpy as np

    vector = np.load(path, allow_pickle=False).reshape(-1).tolist()
    expected = sum(p.numel() for p in params)
    if len(vector) != expected:
        raise ValueError(
            "方向向量长度 %d 与模块 %s 参数总数 %d 不一致" % (len(vector), module_name, expected)
        )
    return vector


def _write_vector_payload(handle, module_name: str, label: str, reading: List[float],
                          vector_dtype: str, output: Path) -> Dict[str, Any]:
    import numpy as np

    vector = np.asarray(reading, dtype=np.float64)
    cast = vector.astype(np.float32 if vector_dtype == "float32" else np.float64)
    digest = "sha256:" + hashlib.sha256(cast.tobytes()).hexdigest()
    payload_path = str(output.parent / (digest.split(":", 1)[-1] + ".grad.bin"))
    cast.tofile(payload_path)
    # sidecar 字段名与 capture artifact 的 sidecar 同纪律（dtype/shape/digest/payload_path），
    # 让 measurement export 的解码边对两类载荷同一套判据。
    row = {"module": module_name, "label": label, "dtype": vector_dtype,
           "shape": [int(cast.size)], "digest": digest, "payload_path": payload_path,
           "n_params": int(cast.size)}
    handle.write(json.dumps({"row": row}, ensure_ascii=False) + "\n")
    return row


def op_gradient(session: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    import torch

    reject_unsupported_primitives(req)
    if req.get("opt_in") is not True:
        raise ValueError(
            "op=gradient 是 L4 采集面：必须在请求里显式 opt_in=true（observe/capture "
            "保持 no_grad 纪律，梯度只从这条显式面走）"
        )
    mode = str(req.get("mode") or "vector")
    if mode not in MODES:
        raise ValueError("mode 必须是 %s，收到 %r" % ("/".join(MODES), mode))
    spec = str(req.get("model") or "")
    if not spec:
        raise ValueError("请求缺 model")
    ids_list, rowset = session.measure_inputs(req)
    if not ids_list:
        raise ValueError("gradient 需要显式 input_ids")
    wanted = req.get("modules")
    if not isinstance(wanted, list) or not wanted or len(set(wanted)) != len(wanted):
        raise ValueError("modules 必须是非空、无重复的 exact 模块路径名单")
    # microbatch 显式声明：0 / 缺省 = 整行一块（显式协议默认；不做 `or 0` 折叠）。
    declared_microbatch = req.get("microbatch")
    if declared_microbatch is None:
        microbatch = WHOLE_ROW_MICROBATCH
    else:
        microbatch = optional_int(declared_microbatch, "microbatch")
    vector_dtype = str(req.get("vector_dtype") or "float32")
    if vector_dtype not in VECTOR_DTYPES:
        raise ValueError(
            "vector_dtype 必须是 %s（载荷落盘 dtype），收到 %r"
            % ("/".join(VECTOR_DTYPES), vector_dtype)
        )
    output = Path(req["evidence_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    loaded = session.load(spec)
    model = getattr(loaded, "model", None)
    if model is None:
        raise ValueError("适配器没有返回模型：%s" % spec)
    manifest = getattr(loaded, "manifest", {}) or {}
    # 梯度需要 grad 图：与 no_grad 面（observe/capture）相反，这里是显式 L4 面。
    for p in model.parameters():
        p.requires_grad_(True)
    resolved = _module_param_map(model, [str(name) for name in wanted])
    device = str(req.get("device") or session.device or "cpu")
    forward_kwargs = dict(req.get("forward_kwargs") or {})
    forward_kwargs.pop("use_cache", None)
    directions = {
        name: _load_direction(req, name, params)
        for name, (_, params) in resolved["found"].items()
    } if mode == "hvp" else {}

    records: List[Dict[str, Any]] = []
    payload_rows: List[Dict[str, Any]] = []
    n_errors = 0
    n_forward = 0
    n_backward = 0
    estimator = {
        "vector": "torch.autograd.grad（loss 对模块参数的一阶梯度；L1 向量载荷）",
        "hvp": "torch.autograd.grad ×2（flat_grad·direction 对参数的反传；L1 向量载荷）",
    }[mode]

    with output.open("w") as handle:
        for row_index, ids in enumerate(ids_list):
            batches = _microbatches(list(ids), microbatch)
            for module_name, (module, params) in resolved["found"].items():
                for batch_index, batch in enumerate(batches):
                    label = "row%d.mb%d" % (row_index, batch_index)
                    try:
                        loss = _teacher_forced_nll(model, batch, device, forward_kwargs)
                        if loss.numel() != 1 or not torch.isfinite(loss):
                            raise ValueError("NLL loss 非有限标量（%s）" % label)
                        n_forward += 1
                        if mode == "hvp":
                            reading = _compute_hvp(loss, params, directions[module_name], device)
                            n_backward += 2
                        else:
                            reading = _compute_grad_vector(loss, params, device)
                            n_backward += 1
                    except RuntimeError as exc:
                        if "GradientNotExecuted" in str(exc):
                            n_errors += 1
                            handle.write(json.dumps({
                                "error": {
                                    "type": "GradientNotExecuted",
                                    "message": "模块 %s 在 %s 没有产生梯度（未参与该批前向）；缺读数不补零"
                                               % (module_name, label),
                                    "where": "gradient %s / %s" % (module_name, label),
                                }
                            }, ensure_ascii=False) + "\n")
                            handle.flush()
                            continue
                        raise
                    row = _write_vector_payload(
                        handle, module_name, label, reading, vector_dtype, output
                    )
                    payload_rows.append({**row, "module_path": module_name})
        # 声明了却不存在的模块：具名 Missing 进 NDJSON（缺模块不补零、不猜前缀）。
        for name in resolved["missing"]:
            handle.write(json.dumps({"error": {
                "type": "Missing",
                "message": "声明的模块 %r 不在模型里（named_modules 无此路径）" % name,
                "where": "gradient modules",
                "hint": "用 named_modules 里的 exact 路径重发请求",
            }}, ensure_ascii=False) + "\n")
        if payload_rows:
            handle.write(json.dumps({"payloads": payload_rows}, ensure_ascii=False) + "\n")
        handle.write(json.dumps({"done": {
            "n_rows": len(ids_list), "n_errors": n_errors, "n_skipped": 0,
            "n_forward": n_forward, "n_backward": n_backward,
            "elapsed_sec": time.monotonic() - started, "device": device,
            "mode": mode, "microbatch": microbatch, "level": "l1",
            "modules_declared": list(wanted), "modules_missing": resolved["missing"],
        }}, ensure_ascii=False) + "\n")
        records.append({"done": {"n_rows": len(ids_list), "n_errors": n_errors,
                                  "n_skipped": 0, "n_forward": n_forward,
                                  "level": "l1"}})
    gc.collect()
    return records
