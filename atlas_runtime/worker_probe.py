"""worker 的可选探针请求参数校验与条件批次构造。"""
from __future__ import annotations

from typing import Any, Dict

#: ``op=intervene`` 臂轴上第一条的名字：**它是参照，不是一条干预**。
#: 权威只有这一处（worker 与测试都从这里读），免得两边各写一遍 "baseline"。
BASELINE_ARM = "baseline"


def probe_extra(req: Dict[str, Any]) -> Dict[str, Any]:
    """读取请求里可选的探针参数；只接受已声明的键，不猜。"""
    extra: Dict[str, Any] = {}
    frame = req.get("attn_frame")
    if frame is not None:
        if frame not in ("all", "evaluated"):
            raise ValueError("attn_frame 只能是 all 或 evaluated")
        extra["attn_frame"] = frame
    topk = req.get("attnflow_topk")
    if topk is not None:
        if isinstance(topk, bool) or (isinstance(topk, float) and not topk.is_integer()):
            raise ValueError("attnflow_topk 必须是正整数")
        try:
            topk = int(topk)
        except (TypeError, ValueError) as exc:
            raise ValueError("attnflow_topk 必须是正整数") from exc
        if topk < 1:
            raise ValueError("attnflow_topk 必须是正整数")
        extra["attnflow_topk"] = topk
    return extra


def condition_cache(req: Dict[str, Any], device: str) -> Dict[str, Dict[str, Any]]:
    """把请求里的 conditions 变成 ConditionReadoutProbe 所需的批次表。

    conditions 的形状（只对单行请求开放）::

      {"C_empty": {"input_ids": [...], "target_ids": [...],
                   "seg_ids": [...], "positions": [...]}, ...}

    `target_ids` 省略时用 input_ids（teacher-forced shift 由 readout 探针完成）；
    `seg_ids` 省略时全 0；`positions` 省略时全 True。数组等长且为一维。
    """
    raw = req.get("conditions")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("probe=condition 必须给非空 conditions 对象")
    try:
        import torch
    except Exception as exc:  # pragma: no cover - import 环境错误
        raise RuntimeError("probe=condition 需要 torch") from exc

    def tensor(values: Any, name: str, dtype: Any) -> Any:
        if (not isinstance(values, list) or not values
                or any(isinstance(value, (list, tuple, dict)) for value in values)):
            raise ValueError("condition %s 必须是非空一维数组" % name)
        try:
            return torch.tensor(values, dtype=dtype, device=device).view(1, -1)
        except Exception as exc:
            raise ValueError("condition %s 不是一维 %s 数组" % (name, dtype)) from exc

    out: Dict[str, Dict[str, Any]] = {}
    for cond_name, spec in raw.items():
        if not isinstance(cond_name, str) or not cond_name:
            raise ValueError("condition 名必须是非空字符串")
        if not isinstance(spec, dict):
            raise ValueError("condition %r 必须是对象" % cond_name)
        ids = tensor(spec.get("input_ids"), "input_ids", torch.long)
        n = int(ids.shape[1])
        tgt_raw = spec.get("target_ids")
        tgt = tensor(tgt_raw, "target_ids", torch.long) if tgt_raw is not None else ids.clone()
        seg_raw = spec.get("seg_ids")
        seg = (tensor(seg_raw, "seg_ids", torch.long)
               if seg_raw is not None else torch.zeros(1, n, dtype=torch.long, device=device))
        pos_raw = spec.get("positions")
        if pos_raw is not None and (not isinstance(pos_raw, list)
                                    or not all(isinstance(value, bool) for value in pos_raw)):
            raise ValueError("condition %r 的 positions 必须是布尔数组" % cond_name)
        pos = (torch.tensor(pos_raw, dtype=torch.bool, device=device).view(1, -1)
               if pos_raw is not None else torch.ones(1, n, dtype=torch.bool, device=device))
        if tgt.shape[1] != n or seg.shape[1] != n or pos.shape[1] != n:
            raise ValueError("condition %r 的 input_ids/target_ids/seg_ids/positions 长度不一致"
                             % cond_name)
        out[cond_name] = {
            "input_ids": ids,
            "target_ids": tgt,
            "seg_ids": seg,
            "positions": pos,
        }
    return out
