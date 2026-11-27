"""atlas_runtime.quant -- **底座量化**（4bit NF4）：让「换了底座」也成为一种可挂载、可计量的东西

为什么要有它：QLoRA 这类挂法是「量化底座 + 适配器」，**底座本身是挂载物的一半**。
没有这一层，运行时只能挂适配器，挂不了「底座被换成 4bit」这件事，
于是「同一个适配器在 4bit 底座上还剩多少效果」这个问题根本无法回答。

本模块只做一件事：**把模型里的二维权重按 4bit NF4 量化并就地替换**，
同时**逐模块记账**（绝对误差 / 相对误差 / 码本占用）⇒ 量化这件事本身可计量、可进挂载卡片。

口径（与 QLoRA 用的 NF4 一致）：
  * 沿**输入维**分块，块大小 64
  * 每块一个 absmax 标量 s = max|x|
  * 归一化 x/s 落到 NF4 的 16 个码本点上（取最近点）
  * 双重量化：块标量 s 本身再按 int8 分块量化（QLoRA 的第二层量化）

**边界（写在这里，不藏）**：本模块只改**权重数值**，不改计算核；
真正的 4bit 推理核（整数 matmul）与本实现的 dequant→bf16 路径在数值上等价，
但**速度**不同（本实现不省显存）。这里要回答的是「底座量化对模型行为的影响」，
不是「4bit 能不能跑快」。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


from . import ir_eval

# NF4 码本（16 个归一化码点，bitsandbytes 的标准取值）
NF4_CODEBOOK: Tuple[float, ...] = (
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
)

DEFAULT_BLOCK = 64          # NF4 的标准块大小（沿输入维）
#: 双重量化（QLoRA 的第二层量化）的默认开关；协议 `quantized:4` 也显式传它。
DEFAULT_DOUBLE_QUANT = True
#: 量化时跳过的角色（嵌入/输出头通常保留原精度）。角色名是模型声明里的词汇。
DEFAULT_SKIP_ROLES: Tuple[str, ...] = ("lm_head", "embed-like")
ROW_CHUNK = 512             # 逐行分块处理 ⇒ 峰值内存与权重行数无关
EPS = 1e-12


def codebook(device=None, dtype=None) -> torch.Tensor:
    """码本张量；dtype 缺省由函数内向 torch 取，不在模块加载时碰重依赖（S4）。"""
    import torch
    import torch
    return torch.tensor(NF4_CODEBOOK, device=device,
                        dtype=torch.float32 if dtype is None else dtype)


def _nearest_code(xn: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
    """xn → 码本最近点的下标（不做 N×16 的广播，靠两次比较定位）。"""
    import torch
    lo = torch.bucketize(xn.contiguous(), cb).clamp(1, cb.numel() - 1) - 1
    c_lo = cb[lo]
    c_hi = cb[(lo + 1).clamp(max=cb.numel() - 1)]
    take_hi = (xn - c_hi).abs() < (xn - c_lo).abs()
    return torch.where(take_hi, (lo + 1).clamp(max=cb.numel() - 1), lo)


def _double_quant(scales: torch.Tensor, block: int = DEFAULT_BLOCK) -> torch.Tensor:
    """块标量再按 int8 分块量化后还原（QLoRA 的第二层量化）。"""
    import torch
    n = scales.numel()
    if n == 0:
        return scales
    nb = max(1, n // block)
    pad = nb * block - n
    s = scales
    if pad:
        s = torch.cat([s, s.new_zeros(pad)])
    s = s.view(nb, block)
    amax = s.abs().amax(dim=1, keepdim=True).clamp_min(EPS)
    q = torch.round(s / amax * 127.0).clamp(-127, 127)
    deq = q / 127.0 * amax
    return deq.view(-1)[:n]


def quantize_nf4(w: torch.Tensor, block: int = DEFAULT_BLOCK,
                 double_quant: bool = DEFAULT_DOUBLE_QUANT) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """w [out, in] → (codes uint8 [out, nb], scales float32 [out, nb], 反量化权重)。"""
    import torch
    if w.dim() != 2:
        raise ValueError("只支持二维权重，收到 %s" % (tuple(w.shape),))
    out_f, in_f = int(w.shape[0]), int(w.shape[1])
    nb = max(1, (in_f + block - 1) // block)
    pad = nb * block - in_f
    dev = w.device
    cb = codebook(dev)
    codes = torch.zeros((out_f, nb, block), dtype=torch.uint8, device=dev)
    scales = torch.zeros((out_f, nb), dtype=torch.float32, device=dev)
    w32 = w.float()
    for r0 in range(0, out_f, ROW_CHUNK):
        r1 = min(out_f, r0 + ROW_CHUNK)
        chunk = w32[r0:r1]                                   # [r, in]
        if pad:
            chunk = torch.cat([chunk, chunk.new_zeros(r1 - r0, pad)], dim=1)
        chunk = chunk.view(r1 - r0, nb, block)
        amax = chunk.abs().amax(dim=-1).clamp_min(EPS)       # [r, nb]
        xn = chunk / amax.unsqueeze(-1)
        idx = _nearest_code(xn.reshape(-1), cb).view(r1 - r0, nb, block)
        codes[r0:r1] = idx.to(torch.uint8)
        sc = amax
        if double_quant:
            sc = _double_quant(sc.reshape(-1), block).view(r1 - r0, nb)
        scales[r0:r1] = sc
    deq = cb[codes.long()] * scales.unsqueeze(-1)            # [out, nb, block]
    deq = deq.reshape(out_f, nb * block)
    if pad:
        deq = deq[:, :in_f]
    return codes, scales, deq.to(w.dtype)


#: 量化记账的 L2 算式所在公式（crates/atlas-formula/formulas/slice.atlas 与
#: estimator.atlas；算术只有一份，在公式库里，Python 只点名）。
_DIFF_FORMULA = "slice_diff"            # x - y（元素差）
_NORM_FORMULA = "slice_norm"            # sqrt(sum(x.*x))（L2 范数）
_NORM_RATIO_FORMULA = "slice_norm_ratio"  # norm(x)/norm(y)（相对误差）


def module_stats(w: torch.Tensor, deq: torch.Tensor, codes: torch.Tensor) -> Dict[str, float]:
    """逐模块记账：量化把这个模块的权重改动了多少。

    **L1/L2 拆分（PY-1）**：``w`` 与 ``deq`` 是直接读数（量化器的输入/输出权重
    张量，本函数只做搬运）；误差范数、权重范数、相对误差是「不访问模型、仅由
    已有值算出」的 L2，不在 Python 里算——经 ``ir_eval`` 把公式名交给 Rust
    （``slice_diff`` → ``slice_norm`` → ``slice_norm_ratio``）。

    与旧实现的差异只有两处，都有意为之：
      * 累加精度：旧实现 fp32 累加，新通道 f64（更准；对拍差 ~5e-8 相对）；
      * 零范数权重（分母为 0）：旧实现返回 ``num/EPS`` 的垃圾大数（会污染
        rel_err_max），现在按「缺失不折叠」纪律显式失败（IrEvalError 带
        CLI 原始说明）——全零权重的模块，相对误差本就是未定义的。
    """
    import torch
    wl = w.detach().float().reshape(-1).tolist()
    dl = deq.detach().float().reshape(-1).tolist()
    diff = ir_eval.evaluate(_DIFF_FORMULA, [("x", wl, "scalar"), ("y", dl, "scalar")],
                            out_unit="scalar")
    abs_err = ir_eval.evaluate(_NORM_FORMULA, [("x", diff, "scalar")], out_unit="scalar")
    fro_norm = ir_eval.evaluate(_NORM_FORMULA, [("x", wl, "scalar")], out_unit="scalar")
    rel_err = ir_eval.evaluate(_NORM_RATIO_FORMULA, [("x", diff, "scalar"), ("y", wl, "scalar")],
                               out_unit="ratio")
    uniq = int(torch.unique(codes).numel())
    return {
        "abs_err": abs_err,
        "rel_err": rel_err,
        "fro_norm": fro_norm,
        "n_params": int(w.numel()),
        "codebook_used": uniq,
    }


def _reduce(values: List[float], formula: str, unit: str) -> float:
    """汇总走 estimator 公式（PY-1：Python 不做聚合算术）；空表 ⇒ NaN。

    空表返回 NaN 是「没有模块可汇总」的显式形态（调用方据此判断），不是把
    缺失折成 0——与旧实现 ``if rel.size else nan`` 的行为一致。
    """
    if not values:
        return float("nan")
    return float(ir_eval.evaluate(formula, [("x", list(values), unit)], out_unit=unit))


def _is_weighted(m: nn.Module) -> bool:
    """是不是「带二维权重、要被量化」的模块。

    **家族差异**：GPT-2 系的投影层是 ``Conv1D``（权重 [in, out]），
    不是 ``nn.Linear``（权重 [out, in]）。只认 Linear 的话，
    换一个家族量化就静默地什么都不做（n_modules=0）—— 那比报错更坏。
    """
    import torch.nn as nn
    if isinstance(m, nn.Linear):
        return True
    try:
        from transformers.pytorch_utils import Conv1D
        return isinstance(m, Conv1D)
    except Exception:
        return False


def _weight_of(m: nn.Module):
    """取权重并**摆成 [out, in]**（Conv1D 的权重是转置的）。"""
    w = m.weight
    try:
        from transformers.pytorch_utils import Conv1D
        if isinstance(m, Conv1D):
            return w, True
    except Exception:
        pass
    return w, False


def quantize_linear_(lin: nn.Module, block: int = DEFAULT_BLOCK,
                     double_quant: bool = DEFAULT_DOUBLE_QUANT) -> Dict[str, float]:
    """就地量化一个带二维权重的模块（权重被替换成反量化后的值）。"""
    import torch
    w, transposed = _weight_of(lin)
    with torch.no_grad():
        src = w.detach().t().contiguous() if transposed else w.detach()
        codes, scales, deq = quantize_nf4(src, block=block, double_quant=double_quant)
        st = module_stats(src, deq, codes)
        if transposed:
            w.data.copy_(deq.t())
        else:
            w.data.copy_(deq)
    del codes, scales
    return st


def target_linears(model: nn.Module, manifest: Optional[Dict[str, Any]] = None,
                   skip_roles: Tuple[str, ...] = ("lm_head", "embed-like"), *, role_bindings=None) -> List[str]:
    """要量化的模块清单（**按角色排除**，不认架构路径）。

    默认跳过 lm_head / 嵌入：这是 QLoRA 的常规做法（输出头与词嵌入保留高精度）。
    """
    import torch
    import torch.nn as nn
    from .output_head import declared_head
    from .tensor_alias import shares_elements
    roles = dict((manifest or {}).get("roles") or {})
    for role, names in (role_bindings or {}).items():
        if not isinstance(names, (list, tuple)) or not names or any(not isinstance(n, str) for n in names):
            raise ValueError(f"role_bindings for {role!r} needs module paths")
        roles[role] = names
    skip_prefix = {str(nm) for role in skip_roles for nm in roles.get(role, ())}
    named = list(model.named_modules())
    protected_objects = []
    protected = {}
    if "lm_head" in skip_roles and "lm_head" not in (role_bindings or {}):
        head, declared = declared_head(model)
        if isinstance(head, nn.Module):
            protected_objects.append(head)
        elif torch.is_tensor(head):
            protected[id(head)] = head
        elif not roles.get("lm_head") and (not declared or head is not None):
            config = getattr(model, "config", None)
            vocab = config.get("vocab_size") if isinstance(config, dict) else getattr(config, "vocab_size", None)
            if vocab or (manifest or {}).get("output_head", {}).get("shape_candidates"):
                raise ValueError("requested lm_head protection is unresolved; supply measured paths in "
                                 "role_bindings.lm_head or select the roles to protect")
    if "embed-like" in skip_roles and not roles.get("embed-like"):
        protected_objects.extend(m for _, m in named if isinstance(m, nn.Embedding))
    def skipped(name):
        return "<root>" in skip_prefix or any(name == p or name.startswith(p + ".") for p in skip_prefix)
    for path in skip_prefix:
        protected_objects.append(model if path == "<root>" else model.get_submodule(path))
    for module in protected_objects:
        protected.update((id(t), t) for t in module.parameters())
        protected.update((id(t), t) for t in module.buffers())
    out: List[str] = []
    for nm, m in named:
        if not _is_weighted(m):
            continue
        if skipped(nm) or any(shares_elements(m.weight, t) for t in protected.values()):
            continue
        out.append(nm)
    return out


def quantize_model_(model: nn.Module, manifest: Optional[Dict[str, Any]] = None,
                    block: int = DEFAULT_BLOCK, double_quant: bool = DEFAULT_DOUBLE_QUANT,
                    skip_roles: Tuple[str, ...] = DEFAULT_SKIP_ROLES,
                    progress: Optional[Any] = None, *, role_bindings=None) -> Dict[str, Any]:
    """把模型的二维权重就地量化到 4bit NF4，返回逐模块账。

    返回：
      {"modules": {模块名: 记账}, "summary": {中位/最大/总参数/总误差}, "scheme": {...}}
    """
    mods = dict(model.named_modules())
    names = target_linears(model, manifest, skip_roles=skip_roles, role_bindings=role_bindings)
    per: Dict[str, Dict[str, float]] = {}
    for i, nm in enumerate(names):
        m = mods.get(nm)
        if m is None or not _is_weighted(m):
            continue
        st = quantize_linear_(m, block=block, double_quant=double_quant)
        per[nm] = st
        if progress is not None and (i % 64 == 0 or i == len(names) - 1):
            progress("量化 %d/%d 个模块（%s）" % (i + 1, len(names), nm))
    rel = [v["rel_err"] for v in per.values()] if per else []
    abs_ = [v["abs_err"] for v in per.values()] if per else []
    npar = int(sum(v["n_params"] for v in per.values()))
    # 汇总是 L2：median/max/mean/sum 全部走 estimator 公式（Python 不留聚合算术）。
    # 公式名直书在调用点（不建模块级分派表：那正是 PY-4 禁的第二张算子表）。
    summary = {
        "n_modules": len(per),
        "n_params": npar,
        "rel_err_median": _reduce(rel, "estimator_median", "ratio"),
        "rel_err_max": _reduce(rel, "estimator_max", "ratio"),
        "rel_err_mean": _reduce(rel, "estimator_mean", "ratio"),
        "abs_err_sum": _reduce(abs_, "estimator_sum", "scalar"),
    }
    return {"modules": per, "summary": summary,
            "scheme": {"name": "nf4", "bits": 4, "block": block,
                       "double_quant": bool(double_quant),
                       "skip_roles": list(skip_roles), "role_bindings": dict(role_bindings or {})}}
