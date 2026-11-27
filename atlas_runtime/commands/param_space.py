#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""param_space.py -- **参数空间**：训练把哪些模块的权重改动了、改了多少。

口径（实测、零 GPU、零前向）：
  LoRA 的更新是 ΔW = scale · B·A（A:(r,in)  B:(out,r)）
  ‖ΔW‖_F² = tr(A Aᵀ Bᵀ B) = Σ (A Aᵀ) ⊙ (Bᵀ B)
    ⇒ 只算两个 r×r 的 Gram 矩阵，**不展开 ΔW**（r=64 时省掉上百倍内存）
  scale = alpha / rank（与既有 LoRA 实现 engine/engine.py 的挂法一致：out + scale·(x Aᵀ)Bᵀ）

**本模块不是进程入口**（设计 §3.2 PY-8）：不解析 argv、没有 argparse。
``:class:`ParamSpaceArgs` + :func:`main` 是这条**执行类**命令的函数形态；
它的命令行表面属于唯一的 ``atlas`` 二进制，落地形态应是 worker op
（``atlas model …`` ⇒ ``python/atlas_worker.py``），见
``work/ir_python_standard_20261101/retired/MANIFEST.md`` 的 worker op 待办清单。
"""
from __future__ import annotations
from atlas_runtime.py_discipline import default

import json
import os
import sys
from dataclasses import dataclass
from typing import Optional


# 仓库根由这个文件自己的位置决定（不在源码里写死某台机器的绝对路径；
# 工件放在哪儿是 atlas_runtime.paths / 认领模型的适配器的事）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from atlas_runtime import ir_eval  # noqa: E402
from atlas_runtime.contract import Axis, Bundle, Caliber, Provenance, Snapshot  # noqa: E402


@dataclass(frozen=True)
class ParamSpaceArgs:
    """一次参数空间读出的输入（全部是**调用方给的**，本模块不设默认值）。"""
    ckpt: str                               # LoRA checkpoint（torch.save 的 dict）
    out: str                                # snapshot 产出目录
    label: str = "lora"                     # 槽名（写进 provenance）
    scale: Optional[float] = None           # 不给 ⇒ 从 ckpt 的 args 读


def frob_ba(a: np.ndarray, b: np.ndarray) -> float:
    """‖B·A‖_F：只走 Gram 矩阵，不展开乘积。

    点积与开方是 L2：交公式库（``slice_dot`` / ``scalar_sqrt``），Python 只搬运（PY-1）。
    """
    import numpy as np
    aa = a @ a.T                      # (r, r)
    bb = b.T @ b                      # (r, r)
    dot = float(ir_eval.evaluate(
        "slice_dot", [("x", aa.ravel().tolist(), "scalar"),
                      ("y", bb.ravel().tolist(), "scalar")], out_unit="scalar"))
    return float(ir_eval.evaluate("scalar_sqrt", [("x", max(0.0, dot), "scalar")],
                                  out_unit="scalar"))


def main(a: ParamSpaceArgs) -> int:
    """一次参数空间读出 ⇒ 落一个 snapshot 目录；返回进程语义的退出码（0/2）。"""
    import numpy as np
    import torch  # 延迟导入：只有真的要读 ckpt 才需要 torch

    obj = torch.load(a.ckpt, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(obj, dict) or not isinstance(obj.get("lora"), dict):
        print("[param_space] ckpt 里没有 lora 段 ⇒ 不出数")
        return 2
    lora = obj["lora"]
    cargs = obj.get("args") or {}
    rank = int(cargs.get("rank", default("rank")))
    if rank <= 0:
        for k in lora:
            if k.endswith(".A"):
                rank = int(lora[k].shape[0])
                break
    if rank <= 0:
        print("[param_space] 推不出 rank ⇒ 不出数")
        return 2
    if a.scale is not None:
        scale = a.scale
    elif cargs.get("scale") is not None:
        scale = float(cargs["scale"])
    elif cargs.get("alpha") is not None:
        scale = float(cargs["alpha"]) / rank
    else:
        print("[param_space] 缺 scale 和 alpha ⇒ 不出数；请显式提供 --scale")
        return 2
    if not np.isfinite(scale):
        raise ValueError("scale 必须是有限值")

    names: list[str] = []
    norms: list[float] = []
    dparams: list[int] = []
    missing_pairs = [k[:-2] for k in lora if k.endswith(".A") and k[:-2] + ".B" not in lora]
    missing_pairs += [k[:-2] for k in lora if k.endswith(".B") and k[:-2] + ".A" not in lora]
    if missing_pairs:
        raise ValueError("LoRA A/B 不成对: %s" % ", ".join(sorted(missing_pairs)))
    for k in sorted(lora.keys()):
        if not k.endswith(".A"):
            continue
        kb = k[:-2] + ".B"
        if kb not in lora:
            continue
        A = lora[k].detach().to(torch.float32).cpu().numpy()
        B = lora[kb].detach().to(torch.float32).cpu().numpy()
        names.append(k[:-2])
        norms.append(frob_ba(A, B) * abs(scale))
        dparams.append(int(A.size + B.size))
    if not names:
        print("[param_space] 没找到成对的 A/B ⇒ 不出数")
        return 2

    arr = np.asarray(norms, dtype=np.float64)
    snap = Snapshot(a.out, snapshot_id=os.path.basename(a.out.rstrip("/")),
                    model={"name": "param-space:%s" % a.label, "arm": a.label,
                           "model_kind": "lora-adapter", "slot": a.label,
                           "ckpt": os.path.abspath(a.ckpt)})
    prov = Provenance(artifact=a.out, script="atlas_runtime/commands/param_space.py",
                      model_hash="", snapshot_id=snap.snapshot_id)
    cal = Caliber(estimator="atlas_runtime.commands.param_space(frobenius_of_BA)",
                  rowset="adapter:%s" % os.path.basename(a.ckpt), n=len(names),
                  aggregation="per_module(sum_over_modules_for_a_block)", scope="n/a",
                  extra={"rank": rank, "scale": scale, "quantity": "||scale*B*A||_F",
                         "note": "低秩更新的 Frobenius 范数；未与基座权重比较（绝对量）"})
    snap.put(Bundle(key="paramspace.delta_norm", value=arr, kind="vector", unit="norm",
                    axes={"module": Axis("module", names)}, caliber=cal, provenance=prov,
                    meta={"meaning": "该模块的 LoRA 更新 ‖scale·B·A‖_F",
                          "scale": scale, "rank": rank,
                          "note": "训练把这个模块的权重改动了多少（绝对量）",
                          "primary_axis": "module"}))
    snap.put(Bundle(key="paramspace.delta_params", value=np.asarray(dparams, dtype=np.float64),
                    kind="vector", unit="count",
                    axes={"module": Axis("module", names)}, caliber=cal, provenance=prov,
                    meta={"meaning": "该模块的低秩参数量 (r·(in+out))",
                          "primary_axis": "module"}))
    man = snap.save()

    order = np.argsort(-arr)
    print("[param_space] 模块数=%d  rank=%d  scale=%.4f" % (len(names), rank, scale))
    print("[param_space] ‖ΔW‖_F 最大 10 个：")
    for i in order[:10]:
        print("    %-52s %.4f" % (names[i], arr[i]))
    print("[param_space] 中位=%.4f  最小=%.4f" % (float(np.median(arr)), float(arr.min())))
    print("[param_space] manifest: %s" % man)
    return 0


