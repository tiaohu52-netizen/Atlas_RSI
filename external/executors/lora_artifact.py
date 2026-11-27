#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lora_artifact.py -- LoRA 因子的**导出 / 回滚 / 留出读数**（外部执行器自用）

从 ``atlas_runtime/commands/train_lora.py`` 迁出（设计 §3.2 PY-3：训练相关的执行体
不住在 Atlas 包里）。这里没有训练步骤，只有：

  * :func:`export_atlas_lora` —— 把 peft 的 state_dict 导成
    ``atlas_runtime.slots.LoRAGroupSlot`` 能挂回去的 ckpt；
  * :func:`lora_state` / :func:`load_lora_state` —— 早停回滚用的因子快照；
  * :func:`evaluate` —— teacher-forced 留出集读数（hit / nll）；
    **这是执行器自己的算术**，不是 Atlas 的读数：Atlas 侧同类量走
    ``ir/producers/model_metrics/`` 的公式（nll / entropy 已有，hit 仍需登记）。

用法上是库，不是命令：``from lora_artifact import export_atlas_lora``。
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def lora_state(peft_model: Any) -> Dict[str, Any]:
    """只存 LoRA 因子（CPU 副本）——回滚 / 候选状态用。"""
    return {k: v.detach().to("cpu").clone()
            for k, v in peft_model.state_dict().items() if ".lora_" in k}


def load_lora_state(peft_model: Any, state: Dict[str, Any]) -> None:
    """把因子快照装回去（``strict=False``：只覆盖 LoRA 因子）。"""
    peft_model.load_state_dict(state, strict=False)


def export_atlas_lora(peft_model: Any, out_dir: str,
                      args_meta: Dict[str, Any]) -> Dict[str, Any]:
    """把 peft 的 state_dict 导成 atlas ``LoRAGroupSlot`` 能读的格式。"""
    import torch
    os.makedirs(out_dir, exist_ok=True)
    sd = peft_model.state_dict()
    names: List[str] = []
    factors: Dict[str, Dict[str, Any]] = {}
    for key, tensor in sd.items():
        if ".lora_A." not in key and ".lora_B." not in key:
            continue
        base = key.split(".lora_")[0]
        # 去掉 peft 注入时加的前缀（base_model.model. / 末尾的 .default）
        for prefix in ("base_model.model.",):
            if base.startswith(prefix):
                base = base[len(prefix):]
        if base.endswith(".default"):
            base = base[: -len(".default")]
        if base not in factors:
            factors[base] = {}
            names.append(base)
        which = "A" if ".lora_A." in key else "B"
        factors[base][which] = tensor.detach().to(torch.float32).cpu()
    for name in names:
        if "A" not in factors[name] or "B" not in factors[name]:
            raise RuntimeError("LoRA 因子不成对：%s" % name)
    ckpt = {
        "lora_names": names,
        "lora": {("%s.%s" % (n, w)): factors[n][w] for n in names for w in ("A", "B")},
        "args": dict(args_meta),
    }
    # 文件名带 %d 模板：**atlas 的 LoRAGroupSlot 用 ckpt % step 取文件**
    path = os.path.join(out_dir, "lora_step%d.pt" % int(args_meta.get("step", 0)))
    torch.save(ckpt, path)
    return {"path": path, "n_modules": len(names),
            "names": names[:8],
            "n_params": int(sum(v.numel() for n in names for v in factors[n].values()))}


def evaluate(model: Any, chapters: List[List[int]], seq_len: int,
             device: str) -> Dict[str, float]:
    """teacher-forced 留出集读数（hit / nll）—— 训练前后各跑一次。"""
    import numpy as np
    import torch
    hits, nlls = [], []
    with torch.no_grad():
        for ch in chapters[:16]:
            ids = torch.tensor([ch[:seq_len]], device=device)
            out = model(input_ids=ids)
            logits = out.logits if hasattr(out, "logits") else out[0]
            lg = logits[:, :-1].float()
            tgt = ids[:, 1:]
            lp = torch.log_softmax(lg, dim=-1)
            top1 = lg.argmax(-1)
            hits.append(float((top1 == tgt).float().mean().item()))
            nlls.append(float((-lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).mean().item()))
    return {"hit": float(np.mean(hits)) if hits else float("nan"),
            "nll": float(np.mean(nlls)) if nlls else float("nan"),
            "n_chapters": len(hits)}


def holdout_nll(out: Any, ids: Any) -> float:
    """一次前向输出 ⇒ 该 batch 的平均逐位置 NLL（执行器自己的算术，见模块头）。"""
    import torch
    logits = out.logits if hasattr(out, "logits") else out[0]
    lg = logits[:, :-1].float()
    tgt = ids[:, 1:]
    lp = torch.log_softmax(lg, dim=-1)
    return float((-lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).mean().item())


def targets_by_role(model: Any, manifest: Dict[str, Any],
                    roles: List[str]) -> List[str]:
    """按**声明角色**挑可挂 LoRA 的线性模块（不认架构名，只认结构判定）。

    ``roles`` 由调用方给出（角色名单是输入，不是执行器的常量）。
    """
    import torch
    from atlas_runtime.tensor_capture import linear_like, module_map
    mods = module_map(model)
    targets: List[str] = []
    for role in roles:
        for nm in (manifest or {}).get("roles", {}).get(role, []) or []:
            mod = mods.get(nm)
            if mod is None:
                continue
            for sub, child in mod.named_modules():
                if sub and linear_like(child) and isinstance(child, torch.nn.Linear):
                    full = "%s.%s" % (nm, sub)
                    if full not in targets:
                        targets.append(full)
    return targets
