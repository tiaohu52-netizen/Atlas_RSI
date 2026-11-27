#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_prescribe.py -- 模型侧只读探针：测量训练前特征，写 atlas.probe/1

只做四件事：
  1. 按模型 tokenizer 把章级文本切成 token 流（ATLSTREAM1），供 Rust 侧画像；
  2. 留出集 teacher-forced baseline（macro by chapter），逐 token 命中位；
  3. 训练段梯度几何：逐模块 rank-r 能量、同秩随机 null、梯度 SNR；
  4. 线性化 headroom：rank-r 梯度方向 + 真实 HVP 曲率（信赖域估计）。

这里不训练、不更新权重；探针产物被 `atlas prescribe screen` 消费。
非训练侧（画像/闸门/校准）全部在 Rust，本文件只负责“跑模型、拿数”。

**本模块不是第二进程入口**（设计 §3.2 PY-8：Python 只有一个进程入口 = worker，由 ``atlas`` 调起）：
不解析 argv、没有 argparse。
这是**执行类**命令的函数形态（typed 入参 + 可调用函数）：命令行表面属于唯一的 ``atlas`` 二进制，落地形态是 worker op（``atlas`` ⇒ ``python/atlas_worker.py``）；待迁 op 清单见 ``work/ir_python_standard_20261101/retired/MANIFEST.md``。
调用形态：``main(ProbePrescribeArgs(...)) -> int``（int 是退出码语义：0 成功 / 非 0 明确失败）。
"""
from __future__ import annotations
from atlas_runtime.py_discipline import recognition
from .. import data_tables, ir_eval, ir_guard

import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import torch
    from torch import nn

from atlas_runtime import paths as _paths      # 机器相关路径的唯一解析处

ROOT = str(_paths.project_root())
sys.path.insert(0, ROOT)


from atlas_runtime.commands.train_lora import (  # noqa: E402
    build_batches,
    load_corpus,
    path_of,
)
from atlas_runtime.declaration import declare, infer_role  # noqa: E402
from atlas_runtime.prescribe_io import (  # noqa: E402
    BOOTSTRAP_SEED,
    chars_of,
    finite,
    now_iso,
    sha256_file,
    write_stream,
)
from ..contract.generated import schema_id

SCRIPT = "atlas_runtime/commands/probe_prescribe.py"
SCHEMA_PROBE = schema_id("probe")


def layer_of(name: str) -> int:
    """模块路径里最后一个数字段就是层号；没有数字段返回 0。"""
    for part in reversed(name.split(".")):
        if part.isdigit():
            return int(part)
    return 0


def _is_linear_like(mod: nn.Module) -> bool:
    """Linear 或 GPT-2 的 Conv1D（二维权重）。"""
    from torch import nn
    if isinstance(mod, nn.Linear):
        return True
    return type(mod).__name__ == "Conv1D" and getattr(mod, "weight", None) is not None \
        and mod.weight.dim() == 2


LINEAR_TARGET_ROLES = data_tables.ref("protocol_tables", "probe_prescribe.linear_target_roles", kind="tuple")


def _config_dict(model: nn.Module) -> Dict[str, Any]:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return {}
    try:
        return json.loads(cfg.to_json())
    except Exception:
        return {k: v for k, v in vars(cfg).items()
                if isinstance(v, (int, float, str, bool)) or v is None}


def _resolve_linear_role(modules: Dict[str, nn.Module], name: str, cfgd: Dict[str, Any]) -> str:
    """叶子 Linear 自身看不到“父模块里有没有 q_proj/c_attn”，沿父路径找角色容器。"""
    role = infer_role(modules[name], cfgd, name)
    parent = name
    for _ in range(4):
        if role in LINEAR_TARGET_ROLES + ("ssm-like", "embed-like", "lm_head"):
            break
        if "." not in parent:
            break
        parent = parent.rsplit(".", 1)[0]
        role = infer_role(modules[parent], cfgd, parent)
    return role


def linear_targets(model: nn.Module) -> List[Tuple[str, str]]:
    """可作为低秩可加算子的模块（逐层 attention/mlp/expert 投影）。

    嵌入与 lm_head 不在此列：低秩适配不该只改词表侧。
    """
    cfgd = _config_dict(model)
    modules = dict(model.named_modules())
    out: List[Tuple[str, str]] = []
    for name, mod in model.named_modules():
        if not _is_linear_like(mod):
            continue
        if not any(seg in name for seg in (".h.", ".layers.", ".blocks.")):
            continue
        if name.endswith("lm_head"):
            continue
        role = _resolve_linear_role(modules, name, cfgd)
        if role in LINEAR_TARGET_ROLES:
            out.append((name, role))
    return out


ROLE_PARAM_ROLES = data_tables.ref("protocol_tables", "probe_prescribe.role_param_roles", kind="tuple")


def parameter_roles(model: nn.Module) -> Dict[str, str]:
    """参数名 → 角色；只保留对目标能量有意义的叶子角色（不含 norm）。"""
    cfgd = _config_dict(model)
    modules = dict(model.named_modules())
    out: Dict[str, str] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        parent = name.rsplit(".", 1)[0] if "." in name else ""
        if not parent or parent not in modules:
            continue
        role = "lm_head" if parent.endswith("lm_head") else _resolve_linear_role(modules, parent, cfgd)
        if role in ROLE_PARAM_ROLES:
            out[name] = role
    return out



def count_chapters(path: str) -> int:
    """原始语料 JSON 的章节数（不做长度过滤）。"""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    chapters = data.get("chapters") if isinstance(data, dict) else data
    return len(chapters) if isinstance(chapters, list) else 0


def _bootstrap_gain_interval(gains: Sequence[float]) -> List[float]:
    """对曲率/seed gain 做 90% bootstrap；n<2 时退化为点区间。

    使用 64 位 LCG 的**高位**取索引：低位在 n=2 时会恒交替，
    会让区间退化成点。
    """
    import numpy as np
    if not gains:
        return [0.0, 0.0]
    if len(gains) == 1:
        v = finite(float(gains[0]))
        return [v, v]
    state = BOOTSTRAP_SEED | 1
    mask = (1 << 64) - 1
    samples: List[float] = []
    for _ in range(1000):
        state = (state * 6364136223846793005 + 1442695040888963407) & mask
        samples.append(float(gains[(state >> 33) % len(gains)]))
    return [finite(float(np.quantile(samples, 0.05))),
            finite(float(np.quantile(samples, 0.95)))]


def eval_holdout(model: nn.Module, tok, holdout: List[List[int]],
                 tpc: float, topk: int = 8) -> Dict[str, Any]:
    """逐章 teacher-forced 读数 + 逐 token 命中位 + 累积 top-k 集合命中位。

    ``holdout_hits_at_k[k-1]`` 是「观测 token 落在模型 top-k 候选集」的逐位置位串：
    它是集合值目标 C 的模型侧下界代理（k=1 即 top-1，必须与 ``holdout_hits`` 一致）。
    位串按章跳过空章，与 ``holdout_hits`` 同序。
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    if topk < 2:
        raise ValueError("topk 必须 >= 2：k=1 已由 holdout_hits 单独记录")
    per_chapter: List[Dict[str, Any]] = []
    hit_bits: List[str] = []
    hit_bits_at_k: List[List[str]] = [[] for _ in range(topk)]
    for ch in holdout:
        n_chars = int(chars_of(tok, ch))
        if len(ch) < 2:
            per_chapter.append({"nll": 0.0, "hit": 0.0, "n_tokens": 0, "n_chars": n_chars})
            continue
        ids = torch.tensor([ch], dtype=torch.long, device=next(model.parameters()).device)
        with torch.no_grad():
            out = model(input_ids=ids)
            logits = out.logits if hasattr(out, "logits") else out[0]
            lg = logits[0, :-1].float()
            tgt = ids[0, 1:]
            nll = F.cross_entropy(lg, tgt, reduction="none")
            k = min(topk, int(lg.shape[-1]))
            cand = lg.topk(k, dim=-1).indices
            in_topk = cand.eq(tgt.unsqueeze(-1))
        per_chapter.append({
            "nll": finite(float(nll.mean().item())),
            "hit": finite(float(in_topk[:, 0].float().mean().item())),
            "n_tokens": int(tgt.numel()),
            "n_chars": n_chars,
        })
        hit_bits.append("".join("1" if v else "0" for v in in_topk[:, 0].tolist()))
        # 累积 top-k：k 增大时命中位只能由 0 变 1，保证单调不减。
        for ki in range(topk):
            width = min(ki + 1, k)
            row = in_topk[:, :width].any(dim=-1)
            hit_bits_at_k[ki].append(
                "".join("1" if v else "0" for v in row.tolist()))
    valid = [c for c in per_chapter if c["n_tokens"] > 0]
    if not valid:
        raise ValueError("holdout 没有有效章节，无法求 baseline（不补 0）")
    # 两条 L2 派生量一次 compute run 拿齐，结果自带 derivation；不在 Python 里
    # 自己折，也不给空输入补一个假装是读数的 0。
    baseline = ir_guard.derive({"x": [c["nll"] for c in valid]}, ["mean"])
    hits = ir_guard.derive({"x": [c["hit"] for c in valid]}, ["mean"])
    baseline_nll = float(baseline["mean"]["value"])
    baseline_hit = float(hits["mean"]["value"])
    return {
        "baseline_nll": finite(baseline_nll),
        "baseline_bpc": finite(ir_eval.evaluate(
            "nats_to_bits", [("x", baseline_nll * tpc, "scalar"), ("base", 2.0, "scalar")],
            out_unit="scalar")),
        "baseline_hit": finite(baseline_hit),
        "n_tokens": int(sum(c["n_tokens"] for c in per_chapter)),
        "aggregation": "macro_by_chapter",
        "per_chapter": per_chapter,
        "holdout_hits": "".join(hit_bits),
        "holdout_hits_at_k": ["".join(row) for row in hit_bits_at_k],
    }


def _null_energies(g: torch.Tensor, rank: int, seeds: int) -> List[float]:
    """随机 rank-r 子空间投影能量，**按 seed 批量计算**。

    逐个 seed 在 DCU 上做 ``qr`` 的启动开销远大于算术本身（168 模块 × 8 seed
    实测 156s）。这里把 8 个正交基拼成一个 ``d × (r·seeds)`` 矩阵，
    一次 matmul 得到全部投影；QR 在 CPU 用 numpy 完成，只传输基矩阵。
    """
    import numpy as np
    import torch
    if rank <= 0 or seeds <= 0 or g.numel() == 0:
        return [0.0] * max(0, seeds)
    # 与 _rank_r 同口径：低精度梯度一律上转 fp32 再做谱/投影数值。
    if g.dtype != torch.float32:
        g = g.float()
    m = g if g.shape[0] >= g.shape[1] else g.t()
    d = int(min(m.shape))
    r = int(min(rank, d))
    if r <= 0:
        return [0.0] * seeds
    bases = []
    for _ in range(seeds):
        a = _rng().standard_normal((d, r))
        q, _ = np.linalg.qr(a)
        bases.append(q)
    q_all = torch.from_numpy(np.ascontiguousarray(np.concatenate(bases, axis=1))).to(
        m.device, dtype=torch.float32)
    proj = m @ q_all
    den = float(m.square().sum().item())
    if den <= 0.0:
        return [0.0] * seeds
    sq = proj.square().sum(dim=0).view(seeds, r).sum(dim=1)
    # 秩能量占比是 L2：交公式库 `ratio`（PY-1）。Python 只出 L1 投影平方和与分母。
    return [finite(ir_eval.ratio_of(float(v), den, "scalar")) for v in sq]


@lru_cache(maxsize=1)
def _rng():
    """惰性单例：保持原来多次调用共享一条随机序列，但不在导入期构造 RNG（S3/S4）。"""
    import numpy as np
    import numpy as np
    return np.random.default_rng(BOOTSTRAP_SEED)


def _rank_r(g: torch.Tensor, rank: int) -> Tuple[float, torch.Tensor]:
    """前 r 个奇异方向 ``g_r = U_r diag(s_r) V_rᵀ`` 与秩能量。

    保留精确 SVD：随机化 SVD 的 q=16 子空间对平坦谱会系统性低估前 8 能量
    （余弦 < 0.2），不能拿来当 tax 的分母。实测 168 模块约 60s。
    """
    import torch
    if rank <= 0 or g.numel() == 0:
        return 0.0, torch.zeros_like(g)
    # bf16/bf16 梯度在 CUDA 上没有 SVD 实现，且低精度奇异值噪声大：
    # 谱读数一律在 fp32 上做（bf16 模型装载省显存，谱计算回到 fp32）。
    # fp32 上转与 SVD 中间量必须即用即弃：排序阶段会对全部候选模块调用本函数，
    # 若保留 fp32 重建，整批模块的保留体积翻倍（实测 30GB+ OOM）。
    orig = g
    orig_dtype = orig.dtype
    if orig_dtype != torch.float32:
        g = g.float()
    u, s, vh = torch.linalg.svd(g, full_matrices=False)
    del g
    r = int(min(rank, s.numel()))
    den = float(s.square().sum().item())
    # 奇异值能量占比是 L2：交公式库 `ratio`（PY-1）。
    energy = (finite(ir_eval.ratio_of(float(s[:r].square().sum().item()), den, "scalar"))
              if den > 0.0 and r > 0 else 0.0)
    if r <= 0:
        return 0.0, torch.zeros(orig.shape, dtype=orig_dtype, device=orig.device)
    gr = ((u[:, :r] * s[:r]) @ vh[:r, :]).to(orig_dtype)
    del u, s, vh
    return energy, gr.contiguous()


def measure_gradients(model: nn.Module, train: List[List[int]], eos_id: Optional[int],
                      seq_len: int, batch: int, rank: int, null_seeds: int,
                      grad_batches: int, hvp_batches: int) -> Dict[str, Any]:
    """两遍测量：一阶梯度几何 + 曲率（HVP）。"""
    import numpy as np
    import torch
    import torch.nn.functional as F
    targets = linear_targets(model)
    if not targets:
        raise RuntimeError("没有找到可挂低秩算子的线性模块")
    batches = build_batches(train, seq_len, batch, seed=0, eos_id=eos_id)
    batches = batches[:max(1, grad_batches)]
    if not batches:
        raise RuntimeError("训练段切不出任何 batch")
    device = next(model.parameters()).device

    modules = dict(model.named_modules())
    params = {name: modules[name].weight for name, _kind in targets}
    acc: Dict[str, Dict[str, Any]] = {}
    for name, kind in targets:
        p = params[name]
        acc[name] = {
            "kind": kind,
            "layer": layer_of(name),
            "g_sum": torch.zeros_like(p.detach()),
            "norm_sum": 0.0,
            "norm_sq_sum": 0.0,
            "fisher_sum": 0.0,
            "g_r": None,
            "rank_energy": 0.0,
        }
    norm_totals: List[float] = []
    layer_norms: Dict[int, List[float]] = {}
    role_params = parameter_roles(model)
    named_params = dict(model.named_parameters())
    role_energy: Dict[str, float] = {r: 0.0 for r in ROLE_PARAM_ROLES}
    # 参数张量 ⇒ 参数名（按对象身份，不按名字拼路径）：autograd.grad 返回的梯度
    # 要能落回 target 里那些模块权重上。
    pname_by_tensor = {id(p): n for n, p in named_params.items()}

    # 不切 eval()：激活检查点依赖 training 标志（HF 分支条件），dropout=0 下
    # train/eval 数值一致，模式由 main() 按 checkpointing 是否启用决定。
    for ids_list in batches:
        ids = torch.tensor(ids_list, dtype=torch.long, device=device)
        out = model(input_ids=ids)
        logits = out.logits if hasattr(out, "logits") else out[0]
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                               ids[:, 1:].reshape(-1))
        # 梯度是**读出**，不是训练步骤：``torch.autograd.grad`` 不写 ``p.grad``、
        # 不累积、没有优化器（原实现是把损失反传进 ``p.grad`` 再清零，
        # 那是训练形态，设计 §3.2 PY-3 禁止在 atlas_runtime 内出现）。
        param_list = list(named_params.values())
        got = torch.autograd.grad(loss, tuple(param_list), allow_unused=True)
        grad_of = {n: g for n, g in zip(named_params.keys(), got)}
        def _sq_sum_fp32(t, chunk=8192):
            """平方和按 fp32 分块累加：整张量 .float() 会造出与参数同大的 fp32 副本，
            在梯度尚未释放的瞬间把峰值顶穿（4B 模型实测 +4GB）。"""
            flat = t.detach().reshape(-1)
            total = 0.0
            for i in range(0, flat.numel(), chunk):
                total += float(flat[i:i + chunk].float().square().sum().item())
            return total

        for pname, role in role_params.items():
            g = grad_of.get(pname)
            if g is not None:
                role_energy[role] += _sq_sum_fp32(g)
        total_sq = 0.0
        per_layer: Dict[int, float] = {}
        for name, _kind in targets:
            p = params[name]
            gname = pname_by_tensor.get(id(p))
            g = grad_of.get(gname) if gname is not None else None
            if g is None:
                raise RuntimeError(f"{name} 没有梯度")
            g = g.detach()
            a = acc[name]
            a["g_sum"].add_(g)
            n = _sq_sum_fp32(g)
            a["norm_sum"] += math.sqrt(n)
            a["norm_sq_sum"] += n
            a["fisher_sum"] += n / g.numel()
            total_sq += n
            per_layer[a["layer"]] = per_layer.setdefault(a["layer"], 0) + n
        norm_totals.append(math.sqrt(total_sq))
        for layer, sq in per_layer.items():
            layer_norms.setdefault(layer, []).append(math.sqrt(sq))
        # 全参数梯度的张量在 role/target 两个读数循环结束后没有存活理由：
        # 不显式释放，它们会一直持有到排序阶段（4B 模型 ≈ 8GB），挤压 SVD 工作区。
        del got, grad_of

    n = len(batches)
    total_norm = ir_eval.mean_of(norm_totals, "scalar")
    # 总体标准差（除以 n）是 L2：交公式库 `population_std`（PY-1）。
    # 它按 `scalar[,]` 喂：一列 n 行，`var_axis0` 沿行归约。
    total_std = float(ir_eval.evaluate("population_std",
                                       [("x", [[v] for v in norm_totals], "scalar")],
                                       out_unit="scalar"))
    total_snr = ir_eval.ratio_of(total_norm, max(total_std, 1e-12), "scalar")

    gdirs: List[torch.Tensor] = []
    gdirs_full: List[torch.Tensor] = []
    hparams: List[torch.Tensor] = []
    mean_sq: Dict[str, float] = {}
    module_out: List[Dict[str, Any]] = []
    norm2_r_total = 0.0
    norm2_full_total = 0.0
    for name, _kind in targets:
        a = acc[name]
        g_mean = a["g_sum"] / n
        energy, gr = _rank_r(g_mean, rank)
        nulls = _null_energies(g_mean, rank, null_seeds)
        a["g_r"] = gr
        a["rank_energy"] = energy
        a["null_energy"] = ir_eval.mean_of(nulls, "scalar") if nulls else 0.0
        a["nulls"] = nulls
        norm2 = float(gr.square().sum().item())
        norm2_r_total += norm2
        norm2_full = float(g_mean.square().sum().item())
        norm2_full_total += norm2_full
        mean_sq[name] = norm2_full
        hparams.append(params[name])
        gdirs.append(gr)
        # gdirs_full 常驻 CPU：HVP 阶段它只作为 grad_outputs 用一次，
        # 常驻 GPU 会在带图 grads + hv_r + hv_f 同时在场时把峰值顶到 5×参数量。
        gdirs_full.append(g_mean.detach().cpu().contiguous())
        # g_sum 在排序后没有存活理由（HVP 的 dot 全在 CPU 重算）——立即释放。
        a["g_sum"] = None
        module_out.append({
            "name": name,
            "layer": a["layer"],
            "kind": a["kind"],
            "target": True,
            "grad_norm": finite(a["norm_sum"] / n),
            "rank_energy": finite(energy),
            "null_energy": finite(a["null_energy"]),
            "fisher_mean": finite(a["fisher_sum"] / n),
        })

    # ---- HVP：分别沿 rank-r 方向与全梯度方向求曲率 ----
    # gain_r 是秩 r 可达到的线性化余量（headroom）；full_gain 是全梯度的一阶
    # 潜力；两者之差才是秩截断的 tax。坐标维数已在 ||g||² 里，曲率是标量。
    hvp_n = min(max(1, hvp_batches), len(batches))
    curv_r: List[float] = []
    curv_f: List[float] = []
    for ids_list in batches[:hvp_n]:
        ids = torch.tensor(ids_list, dtype=torch.long, device=device)
        out = model(input_ids=ids)
        logits = out.logits if hasattr(out, "logits") else out[0]
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                               ids[:, 1:].reshape(-1))
        # 显存编排：带图 grads + hv_r + hv_f + gdirs 都是参数量级张量，
        # 同时驻留 4B 模型 = 5×8GB。gdirs_full 常驻 CPU、按需上卡；
        # hv 算完立即下移 CPU，点积在 CPU 做（标量归约，代价秒级）。
        grads = torch.autograd.grad(loss, hparams, create_graph=True, allow_unused=False)
        hv_r = torch.autograd.grad(grads, hparams, grad_outputs=gdirs,
                                   retain_graph=True, allow_unused=False)
        hv_r_cpu = [h.detach().cpu() for h in hv_r]
        del hv_r
        gdirs_full_gpu = [t.to(device, non_blocking=True) for t in gdirs_full]
        hv_f = torch.autograd.grad(grads, hparams, grad_outputs=gdirs_full_gpu,
                                   retain_graph=False, allow_unused=False)
        del grads, gdirs_full_gpu
        hv_f_cpu = [h.detach().cpu() for h in hv_f]
        del hv_f
        dot_r = sum(float((h.cpu() * g.cpu()).sum().item()) for h, g in zip(hv_r_cpu, gdirs))
        dot_f = sum(float((h * g).sum().item()) for h, g in zip(hv_f_cpu, gdirs_full))
        n2_r = sum(float((g.cpu() * g.cpu()).sum().item()) for g in gdirs)
        n2_f = sum(float((g * g).sum().item()) for g in gdirs_full)
        del hv_r_cpu, hv_f_cpu
        curv_r.append(max(dot_r / max(n2_r, 1e-12), 1e-8))
        curv_f.append(max(dot_f / max(n2_f, 1e-12), 1e-8))
    # 曲率均值与「线性化可降 loss」都是 L2：均值交 `estimator_mean`，
    # 比值交 `ratio`（PY-1）。Python 只出 L1 的曲率逐批值与梯度平方和。
    curvature = ir_eval.mean_of(curv_r, "scalar") if curv_r else 1e-8
    curvature_full = ir_eval.mean_of(curv_f, "scalar") if curv_f else 1e-8
    lam = 1e-3 * curvature + 1e-12
    lam_full = 1e-3 * curvature_full + 1e-12
    gain = ir_eval.ratio_of(0.5 * norm2_r_total, curvature + lam, "scalar")
    gain_interval = _bootstrap_gain_interval(ir_eval.batch_values(
        "ratio", [[("x", 0.5 * norm2_r_total, "scalar"),
                   ("y", c + 1e-3 * c + 1e-12, "scalar")] for c in curv_r],
        out_unit="ratio"))
    full_gain = ir_eval.ratio_of(0.5 * norm2_full_total, curvature_full + lam_full, "scalar")
    full_interval = _bootstrap_gain_interval(ir_eval.batch_values(
        "ratio", [[("x", 0.5 * norm2_full_total, "scalar"),
                   ("y", c + 1e-3 * c + 1e-12, "scalar")] for c in curv_f],
        out_unit="ratio"))
    # null 方向 = 随机秩 r 子空间对**平均梯度**的投影；尺度必须用 ||mean g||²，
    # 不能用逐 batch 的 E||g||²（后者把 batch 噪声也算成可学增益）。
    null_gains = []
    for si in range(max(0, null_seeds)):
        n2 = 0.0
        for name, _kind in targets:
            n2 += mean_sq[name] * acc[name]["nulls"][si]
        null_gains.append(0.5 * n2 / (curvature + lam))
    null_value = ir_eval.mean_of(null_gains, "scalar") if null_gains else 0.0
    null_interval = _bootstrap_gain_interval(null_gains)

    layers_out = []
    for layer in sorted(layer_norms):
        vals = layer_norms[layer]
        # 逐层均值与总体标准差是 L2：交 `estimator_mean` / `population_std`（PY-1）。
        mean = ir_eval.mean_of(vals, "scalar")
        std = float(ir_eval.evaluate("population_std",
                                     [("x", [[v] for v in vals], "scalar")],
                                     out_unit="scalar"))
        layers_out.append({
            "layer": layer,
            "grad_norm": finite(mean),
            "snr": finite(mean / max(std, 1e-12)),
        })

    return {
        "n_batches": n,
        "rank": rank,
        "null_seeds": null_seeds,
        "total_norm": finite(total_norm),
        "snr": finite(total_snr),
        "role_energy": {k: finite(v) for k, v in role_energy.items()},
        "layers": layers_out,
        "modules": module_out,
        "linearized_gain": {"value": finite(gain), "interval": gain_interval},
        "full_gain": {"value": finite(full_gain), "interval": full_interval},
        "null_gain": {"value": finite(null_value), "interval": null_interval},
    }



@dataclass(frozen=True)
class ProbePrescribeArgs:
    """训练前只读探针的全部输入（数值都是调用方给的口径，不是模块常量）。"""
    model: str
    corpus: str
    out: str
    seq_len: int
    batch: int
    rank: int
    null_seeds: int
    grad_batches: int
    topk: int
    train_chapters: int
    holdout_chapters: int
    device: str
    seed: int
    corpus_id: Optional[str] = None
    stream_out: Optional[str] = None
    hvp_batches: Optional[int] = None
    dtype: Optional[str] = None


def main(a: ProbePrescribeArgs) -> int:
    from dataclasses import replace
    from atlas_runtime.device import resolve_device
    import numpy as np
    import torch
    a = replace(a, device=resolve_device(a.device))
    t0 = time.time()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = path_of(a.model)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos_id = tok.eos_token_id
    pt_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}.get(a.dtype or "fp32")
    if pt_dtype is None:
        raise SystemExit("dtype 只支持 fp32 / bf16")
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=pt_dtype, trust_remote_code=True)
    model.to(a.device)
    model.eval()
    # probe 只读不训练，但一阶梯度读数要走完整 backward：4B 级模型在 32GB 卡上
    # 没有激活检查点就是贴着显存上限。开 checkpointing 用 ~30% 时间换掉激活大头。
    # 注意 HF 的检查点分支是 `gradient_checkpointing and self.training`：
    # 必须保持 train() 模式检查点才生效（dropout=0，数值不受影响）。
    if a.device.startswith("cuda"):
        # probe 用 torch.autograd.grad(loss, inputs=...) 读梯度：reentrant 检查点
        # 与之不兼容，必须 non-reentrant。
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model.train()
    if hasattr(model, recognition("impl_switch_fn")):
        # SDPA/flash 的二阶导未实现；eager 与 SDPA 数学等价，HVP 才能覆盖全部模型。
        model.set_attn_implementation("eager")

    chapters = load_corpus(
        a.corpus, tok, a.train_chapters + a.holdout_chapters,
        min_len=min(64, a.seq_len))
    if len(chapters) <= a.holdout_chapters:
        raise SystemExit("语料章节不足：训练段为空")
    chapters = [ch[:a.seq_len] for ch in chapters]
    holdout = chapters[-a.holdout_chapters:]
    train = chapters[:-a.holdout_chapters]

    stream_path = a.stream_out or os.path.splitext(a.out)[0] + ".bin"
    os.makedirs(os.path.dirname(os.path.abspath(stream_path)), exist_ok=True)
    vocab_size = int(getattr(model.config, "vocab_size", 0))
    stream_sha = write_stream(stream_path, chapters, vocab_size)

    train_tokens = sum(len(ch) for ch in train)
    holdout_tokens = sum(len(ch) for ch in holdout)
    train_chars = sum(int(chars_of(tok, ch)) for ch in train)
    holdout_chars = sum(int(chars_of(tok, ch)) for ch in holdout)
    tpc = (holdout_tokens / holdout_chars) if holdout_chars > 0 else 0.0

    if a.topk < 2:
        raise SystemExit("--topk 必须 >= 2")
    ev = eval_holdout(model, tok, holdout, tpc, a.topk)
    grad = measure_gradients(
        model, train, eos_id, a.seq_len, a.batch, a.rank,
        a.null_seeds, a.grad_batches,
        a.hvp_batches if a.hvp_batches is not None else a.grad_batches)

    manifest = declare(model, name=a.model)
    decl_hash = "sha256:" + hashlib.sha256(
        json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    corpus_id = a.corpus_id or os.path.basename(a.corpus).replace(".json", "")
    artifact = {
        "schema": SCHEMA_PROBE,
        "model": {
            "id": a.model,
            "family": str(getattr(model.config, "model_type", "unknown")),
            "n_params": int(manifest["n_params"]),
            "n_layers": int(manifest["n_layers"]),
            "vocab_size": vocab_size,
            "weight_hash": manifest["weight_hash"],
            "declaration_hash": decl_hash,
            "targetable_roles": list(LINEAR_TARGET_ROLES),
        },
        "corpus": {
            "id": corpus_id,
            "path": os.path.abspath(a.corpus),
            "fingerprint": "sha256:" + sha256_file(a.corpus),
            "stream": os.path.abspath(stream_path),
            "stream_sha256": stream_sha,
            "n_chapters": len(chapters),
            "n_chapters_total": count_chapters(a.corpus),
            "train_chapters": len(train),
            "holdout_chapters": len(holdout),
            "seq_len": a.seq_len,
            "train_tokens": train_tokens,
            "holdout_tokens": holdout_tokens,
            "train_chars": train_chars,
            "holdout_chars": holdout_chars,
            "tokens_per_char": finite(tpc),
        },
        "eval": ev,
        "gradient": grad,
        "tokenizer": {"id": os.path.basename(path), "eos_id": eos_id},
        "created_at": now_iso(),
        "script": SCRIPT,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("probe %s: baseline %.4f nats/token, gain %.6f, null %.6f, %.1fs"
          % (a.out, ev["baseline_nll"], grad["linearized_gain"]["value"],
             grad["null_gain"]["value"], time.time() - t0), flush=True)
    return 0
