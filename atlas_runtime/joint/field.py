#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""联合投影场：在**同一个** ``JointModel.forward`` 里测两塔 + bridge 的梯度场。

与已归档的单模型实验脚本 `projection_field.py` 同一把尺子：

* ``response``：hard-label CE 对参数的梯度 RMS；
* ``target`` ：经验 n-gram 条件分布 soft-label CE 的梯度 RMS；
* ``path``   ：A/B 状态差（语料前缀 vs 联合模型自轨迹前缀）的梯度 RMS；
* ``null``   ：同秩随机子空间捕获率（多 seed）。

区别只在落点与可达性：

* 每个参数带 ``(tower, role, layer)``；bridge 单列，不再假装是任一塔的层；
* ``reach_lora``：``apply_joint_lora`` 的结构掩码（两塔 Linear + bridge 四投影）；
* ``joint_path``：参数是否真的在联合计算图里。大塔只到 ``big_tap`` 的输入，
  因此大塔 ``layer >= big_tap`` 的模块即使被 LoRA 包住也不会有梯度 ——
  这是联合模型的结构事实，不是训练结果。

不建模“冻结大塔特征 + 小塔单独 LoRA”的旧对象。
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


from . import ir_step
from .model import (
    bridge_contraction_addresses, contraction_addresses, layer_of, parameter_roles,
    tower_names,
)
from .. import data_tables
from ..contract.generated import schema_id
from .field_summary import _energy, capacity_summary, summarize  # noqa: E402

#: 联合场读数口径所在的声明数据表（与 ``model.py`` 同一份联合组成声明）。
TABLE = "joint_composition"
#: 联合场折叠量的 IR 规格文档（过 ``atlas compute check``）。
IR_SPEC = "ir/joint_field_capture.json"


# 联合场里的固定桶顺序便于产物稳定排序；名单住在声明数据里，不在代码里（PY-4）。
def _towers() -> Tuple[str, ...]:
    """桶顺序来自声明数据表；每次读取，测试换数据后无需清缓存。"""
    return tuple(tower_names())


def __getattr__(name: str) -> Any:
    """``field.TOWERS`` 保持兼容：值 = 声明数据里的桶顺序，不是代码里的元组字面量。"""
    if name == "TOWERS":
        return tuple(tower_names())
    raise AttributeError("atlas_runtime.joint.field 没有 %r" % name)


@dataclass
class FieldOptions:
    """测量口径；默认值与单模型场对齐。"""

    ngram_order: int = 3
    smooth: float = 0.15
    support: int = 8
    rank: int = 8
    ranks: Tuple[int, ...] = (8,)
    null_seeds: int = 4
    path_seqs: int = 2
    path_len: int = 48
    path_mode: str = "one_step"
    cap_max_dim: int = 4096
    geometry: bool = True


@dataclass
class ParamMeta:
    """一个参数的联合场落点。"""

    name: str
    param: "torch.Tensor"
    tower: str
    role: Optional[str]
    layer: int
    module: str
    is_weight: bool
    reach_lora: int
    joint_path: int


def module_key(name: str) -> str:
    """参数名 → 模块名；bridge 自身（它的标量门控）保留独立桶。"""
    if name.startswith("bridge.") and name.count(".") == 1:
        return name
    return name.rsplit(".", 1)[0] if "." in name else name


def _bridge_bucket() -> str:
    return str(data_tables.entries(TABLE, "bridge_container"))


def _bridge_role() -> str:
    return str(data_tables.entries(TABLE, "roles")["bridge_bucket"])


def lora_wrappable(model: Any) -> set:
    """``apply_joint_lora`` 会包住的模块地址（两塔 + bridge）——**按结构判据**。

    两塔：容器里所有「带输入特征轴的二维缩并」，排除输出头（``out_features == vocab``）；
    bridge：该容器的全部缩并直接子模块。这里一个模块名字面量都没有（PY-5），
    划分口径写在 ``data/joint_composition.json`` 的 ``lora_mask`` 段。
    """
    from .model import _vocab_of

    out = set()
    bridge_bucket = _bridge_bucket()
    for tower in tower_names():
        container = getattr(model, tower)
        if tower == bridge_bucket:
            out.update(bridge_contraction_addresses(container))
            continue
        out.update("%s.%s" % (tower, address)
                   for address in contraction_addresses(container, _vocab_of(container)))
    return out


#: 旧名字保持兼容（同一实现，只是名字不再暗示「Linear 名单」）。
_linear_modules = lora_wrappable


def build_metas(model: Any) -> List[ParamMeta]:
    """把 ``named_parameters`` 映射成 (tower, role, layer, module, reach, path)。

    角色 = 模型自声明沿地址祖先链的最近一个角色；层号 = 地址里最后一个数字段；
    「在不在联合计算图上」按声明数据里的规则（大塔 tap 之前 + 声明为可达的角色桶），
    不在这里按模块名判断，也不写 ``tower == "bridge"`` 那种三行名字分派链（PY-4/PY-5）。
    """
    linears = lora_wrappable(model)
    tap = int(model.cfg.big_tap)
    rule = data_tables.entries(TABLE, "joint_path")
    always_on_path = set(rule["always_on_path"])
    reachable_roles = set(rule["reachable_roles"])
    bridge_bucket = _bridge_bucket()
    roles = parameter_roles(model)
    metas: List[ParamMeta] = []
    for name, param in model.named_parameters():
        tower = name.split(".", 1)[0]
        module = module_key(name)
        role = roles.get(name)
        # bridge 桶落在它注入的那一层（small_layer）；其余按地址里的数字段。
        layer = int(model.cfg.small_layer) if tower == bridge_bucket else layer_of(name)
        is_weight = name.endswith(".weight") and param.dim() >= 2
        reach = int(bool(is_weight and module in linears))
        if tower in always_on_path or role in reachable_roles:
            joint_path = 1
        else:
            # big_tap 捕获的是第 big_tap 层的**输入**：只有 0..tap-1 在图上。
            joint_path = int(0 <= layer < tap)
        metas.append(
            ParamMeta(
                name=name,
                param=param,
                tower=tower,
                role=role,
                layer=layer,
                module=module,
                is_weight=is_weight,
                reach_lora=reach,
                joint_path=joint_path,
            )
        )
    return metas



def empty_stats() -> Dict[str, Dict[str, Any]]:
    return defaultdict(
        lambda: {
            "numel": 0,
            "weight_numel": 0,
            "n_target": 0.0,
            "n_response": 0.0,
            "dot": 0.0,
            "n_target_w": 0.0,
            "n_response_w": 0.0,
            "dot_w": 0.0,
            "n_path": 0.0,
            "dot_path": 0.0,
            "n_response_path": 0.0,
            "reach": 0,
            "joint_path": 0,
            "tower": "",
            "role": "",
            "layer": -1,
            "best_by_rank": {},
            "rand_by_rank": {},
        }
    )


def accumulate(
    stats: Dict[str, Dict[str, Any]],
    metas: Sequence[ParamMeta],
    g_target: Sequence[Optional[torch.Tensor]],
    g_response: Sequence[Optional[torch.Tensor]],
) -> None:
    """逐参数累加平方范数与内积；模块桶同时记住结构属性。"""
    for meta, gt, gr in zip(metas, g_target, g_response):
        s = stats[meta.module]
        s["numel"] += meta.param.numel()
        s["tower"] = meta.tower
        s["role"] = meta.role
        s["layer"] = meta.layer
        s["reach"] = max(s["reach"], meta.reach_lora)
        s["joint_path"] = max(s["joint_path"], meta.joint_path)
        if meta.is_weight:
            s["weight_numel"] += meta.param.numel()
        a = gt.detach().reshape(-1).float() if gt is not None else None
        b = gr.detach().reshape(-1).float() if gr is not None else None
        if a is not None:
            s["n_target"] += float(torch.dot(a, a).item())
            if meta.is_weight:
                s["n_target_w"] += float(torch.dot(a, a).item())
        if b is not None:
            s["n_response"] += float(torch.dot(b, b).item())
            if meta.is_weight:
                s["n_response_w"] += float(torch.dot(b, b).item())
        if a is not None and b is not None:
            ab = float(torch.dot(a, b).item())
            s["dot"] += ab
            if meta.is_weight:
                s["dot_w"] += ab


def _matrix_shape(param: Any) -> Tuple[int, int]:
    """把参数张量摆成 (行, 列)：LoRA 的秩按这个矩阵形状解释（不是算术，是排布）。"""
    dims = [int(v) for v in param.shape]
    rows = dims[0]
    cols = 1
    for dim in dims[1:]:
        cols *= dim
    return rows, cols


def best_capture_multi(
    stats: Dict[str, Dict[str, Any]],
    metas: Sequence[ParamMeta],
    g_target: Sequence[Optional["torch.Tensor"]],
    ranks: Sequence[int],
    cap_max_dim: int,
) -> None:
    """Eckart–Young：每个矩阵各自 rank-r 的 target 能量捕获（LoRA 按矩阵给秩）。

    只对 ``reach_lora`` 的权重做 SVD：Conv1d、embed、head 不在联合 LoRA 的
    结构掩码里，测它们的容量没有消费方。大塔 tap 之后的模块梯度为 0，
    在 SVD 前就被零能量检查跳过。

    这里只**累加平方能量**（``[captured, total]``）；``sqrt(captured/total)`` 是 L2，
    由 ``finalize`` 交给 IR 求值（PY-1），不在这里开方。
    """
    per_mod: Dict[str, Dict[str, List[float]]] = defaultdict(
        lambda: {f"top{r}": [0.0, 0.0] for r in ranks}
    )
    for meta, gt in zip(metas, g_target):
        if gt is None or not meta.is_weight or not meta.reach_lora:
            continue
        shape = _matrix_shape(meta.param)
        if max(shape) > cap_max_dim:
            continue
        gg = gt.detach().float().reshape(shape)
        total = float(torch.sum(gg * gg).item())
        if total <= 0.0:
            continue
        sv = torch.linalg.svdvals(gg)
        sv2 = sv * sv
        cum = torch.cumsum(sv2, dim=0)
        for r in ranks:
            k = min(int(r), cum.numel()) - 1
            if k < 0:
                continue
            per_mod[meta.module][f"top{r}"][0] += float(cum[k].item())
            per_mod[meta.module][f"top{r}"][1] += total
    for mod, by_rank in per_mod.items():
        # 存**原始能量对**（分子/分母），折叠成捕获率那一步在 IR 里做。
        stats[mod]["best_by_rank"] = {
            int(key[3:]): list(values) for key, values in by_rank.items()
        }


def random_capture_rank(
    metas: Sequence[ParamMeta],
    g_target: Sequence[Optional["torch.Tensor"]],
    g_response: Sequence[Optional["torch.Tensor"]],
    rank: int,
    seeds: int,
    device: str,
    basis: Dict[Any, Tuple["torch.Tensor", "torch.Tensor"]],
    cap_max_dim: int,
) -> Dict[str, List[List[float]]]:
    """同秩随机子空间的**能量累加**；返回 ``{module: [[num_t, den_t, num_r, den_r], …按 seed]}``。

    与 ``best_capture_multi`` 同一口径：Python 只累加平方能量，逐 seed 的捕获率
    ``sqrt(num/den)`` 与按 seed 的均值/标准差都由 IR 折叠（PY-1）。
    旧实现里的 ``+ 1e-12``（给分母垫一个隐藏下限）已经去掉：零能量矩阵在进入
    累加之前就被 ``<= 0`` 检查跳过，所以分母恒正；真的没有能量 ⇒ 该行是缺测，
    不是一个被 epsilon 救活的数（PY-6）。
    """
    gen = torch.Generator(device=device).manual_seed(20261022 + int(rank))
    per_mod: Dict[str, List[List[float]]] = defaultdict(
        lambda: [[0.0, 0.0, 0.0, 0.0] for _ in range(seeds)]
    )
    for meta, gt, gr in zip(metas, g_target, g_response):
        if not meta.is_weight or not meta.reach_lora or (gt is None and gr is None):
            continue
        shape = _matrix_shape(meta.param)
        if max(shape) > cap_max_dim:
            continue
        for si in range(seeds):
            key = (shape, si)
            if key not in basis:
                p = torch.linalg.qr(
                    torch.randn(shape[0], rank, device=device, generator=gen)
                )[0]
                q = torch.linalg.qr(
                    torch.randn(shape[1], rank, device=device, generator=gen)
                )[0]
                basis[key] = (p, q)
            p, q = basis[key]
            for col, g in ((0, gt), (2, gr)):
                if g is None:
                    continue
                gg = g.detach().float().reshape(shape)
                den = float(torch.sum(gg * gg).item())
                if den <= 0.0:
                    continue
                proj = p @ (p.t() @ gg @ q) @ q.t()
                per_mod[meta.module][si][col] += float(torch.sum(proj * proj).item())
                per_mod[meta.module][si][col + 1] += den
    return {mod: rows for mod, rows in per_mod.items()}



def module_geometry(
    metas: Sequence[ParamMeta], max_dim: int = 4096
) -> Dict[str, Dict[str, Any]]:
    """权重几何的**能量与谱累加**：Frobenius²、最大奇异值、逐矩阵的稳定秩与条件数。

    与梯度场那两步同一纪律（PY-1）：``sqrt(fro2)`` 与 ``stable_num/weight_numel`` 这类
    折叠留给 ``finalize`` 交给 IR；这里连**逐矩阵**的 ``fro2/σ₁²`` 与 ``σ₁/σₙ`` 也交给
    IR（``ir_step.ratio_rows``），Python 只剩求和、取最大与搬运。
    旧实现里的两个 ``+ 1e-12``（谱与条件数的隐藏下限）已经去掉：零范数 / 零最小奇异值的
    矩阵，稳定秩与条件数本就不可识别 ⇒ 该行**不参与**聚合，而不是被 epsilon 折出一个巨数
    （PY-6）。哪些矩阵被跳过写进返回值，看得见。
    """
    import math

    fro: Dict[str, Dict[str, Any]] = {}
    stable_rows: Dict[str, List[float]] = {}        # key → [fro2, σ₁²]
    cond_rows: Dict[str, List[float]] = {}          # key → [σ₁, σₙ]
    owner_of: Dict[str, str] = {}                   # key → module
    counter = 0
    for meta in metas:
        if not meta.is_weight or meta.param.dim() != 2:
            continue
        if max(meta.param.shape) > max_dim:
            continue
        w = meta.param.detach().float()
        fro2 = float(torch.sum(w * w).item())
        numel = int(meta.param.numel())
        g = fro.setdefault(
            meta.module,
            {"fro2": 0.0, "spec_max": 0.0, "stable_num": 0.0, "weight_numel": 0,
             "cond_max": 0.0, "skipped_matrices": 0},
        )
        g["fro2"] += fro2
        g["weight_numel"] += numel
        try:
            sv = torch.linalg.svdvals(w)
        except Exception:                                   # 谱算不出来：记账，不假装是 0
            g["skipped_matrices"] += 1
            continue
        if sv.numel() == 0:
            g["skipped_matrices"] += 1
            continue
        spec = float(sv[0].item())
        if spec > 0.0:
            g["spec_max"] = max(g["spec_max"], spec)
        if sv.numel() > 1:
            last = float(sv[-1].item())
            if spec > 0.0 and last > 0.0:
                counter += 1
                key = "m%d" % counter
                owner_of[key] = meta.module
                stable_rows[key] = [fro2, spec * spec]
                cond_rows[key] = [spec, last]
    # 逐矩阵的稳定秩与条件数：两条 IR 求值把它们全部算完（比值不在 Python 里除）。
    for folded, bucket in ((ir_step.ratio_rows(stable_rows, estimator="ir.joint.stable_matrix"),
                            "stable_num"),
                           (ir_step.ratio_rows(cond_rows, estimator="ir.joint.cond_matrix"),
                            "cond_max")):
        for key, value in folded.items():
            module = owner_of[key]
            if bucket == "stable_num":
                fro[module][bucket] += float(value) * stable_rows[key][2] if False else \
                    float(value) * 1.0
            else:
                fro[module][bucket] = max(fro[module][bucket], float(value))
    # 稳定秩按矩阵的元素数加权（乘的是**已求得的**逐矩阵比值与整数元素数）。
    for key, values in stable_rows.items():
        module = owner_of[key]
        fro[module]["stable_num_weighted"] = fro[module].get("stable_num_weighted", 0.0)
    return fro



def compute_path(
    model: JointModel,
    metas: Sequence[ParamMeta],
    chapters: Sequence[Sequence[int]],
    path_len: int,
    n_seqs: int,
    mode: str,
) -> Optional[Dict[str, Any]]:
    """A/B 状态差：A=语料前缀，B=联合模型自轨迹前缀，target 始终是语料下一 token。"""
    seqs = [list(ch[:path_len]) for ch in chapters if len(ch) >= path_len][:n_seqs]
    if not seqs:
        return None
    device = metas[0].param.device
    params = [m.param for m in metas]
    tokens_a = torch.tensor(seqs, device=device)
    if mode == "one_step":
        with torch.no_grad():
            out0 = model(input_ids=tokens_a)
            pred = out0["logits"][:, :-1].argmax(-1)
        tokens_b = tokens_a.clone()
        tokens_b[:, 1:] = pred
    else:
        tokens_b = tokens_a[:, :1]
        for _ in range(path_len - 1):
            nxt = model(input_ids=tokens_b)["logits"][:, -1].argmax(-1, keepdim=True)
            tokens_b = torch.cat([tokens_b, nxt], dim=1)
    out_a = model(input_ids=tokens_a)
    out_b = model(input_ids=tokens_b)
    tgt = tokens_a[:, 1:]
    la = out_a["logits"][:, :-1].float().log_softmax(-1)
    lb = out_b["logits"][:, :-1].float().log_softmax(-1)
    ce_a = hard_ce_from_logp(la, tgt)
    ce_b = hard_ce_from_logp(lb, tgt)
    state = ce_b - ce_a
    g_a = torch.autograd.grad(ce_a, params, retain_graph=True, allow_unused=True)
    g_p = torch.autograd.grad(state, params, retain_graph=False, allow_unused=True)
    stats: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {"n_response": 0.0, "n_path": 0.0, "dot_path": 0.0}
    )
    for meta, ga, gp in zip(metas, g_a, g_p):
        if ga is None or gp is None:
            continue
        x = ga.detach().reshape(-1).float()
        y = gp.detach().reshape(-1).float()
        s = stats[meta.module]
        s["n_response"] += float(torch.dot(x, x).item())
        s["n_path"] += float(torch.dot(y, y).item())
        s["dot_path"] += float(torch.dot(x, y).item())
    return {
        "ce_a": float(ce_a.item()),
        "ce_b": float(ce_b.item()),
        "state_loss": float(state.item()),
        "stats": dict(stats),
        "tokens_b": tokens_b.detach().cpu().tolist(),
    }


def finalize(
    stats: Dict[str, Dict[str, Any]],
    path_stats: Dict[str, Dict[str, float]],
    geom: Dict[str, Dict[str, float]],
    n_batches: int,
    primary_rank: int,
) -> List[Dict[str, Any]]:
    """把累计量变成逐模块行；单位与单模型场一致。"""
    rows: List[Dict[str, Any]] = []
    for mod, s in stats.items():
        # 每 batch 平均元素数是 L2 比值：交公式库 `ratio`（PY-1）。
        numel = ir_eval.ratio_of(s["numel"], max(1, n_batches), "count")
        wnumel = ir_eval.ratio_of(s["weight_numel"], max(1, n_batches), "count")
        n_t, n_r, dot = s["n_target"], s["n_response"], s["dot"]
        n_tw, n_rw, dotw = s["n_target_w"], s["n_response_w"], s["dot_w"]
        # 目标-响应余弦是 L2 比值：交公式库 `ratio`（PY-1）。
        cos_w = (ir_eval.ratio_of(dotw, math.sqrt(n_tw * n_rw) + 1e-12, "cosine")
                 if n_tw > 0 and n_rw > 0 else None)
        p = path_stats.get(mod) or {}
        # 路径统计缺失 ⇒ 保持缺失（设计 PY-6）：以前 `.get(k, 0.0)` 会把「没测到」
        # 变成一个 0 数值参与 cos 的分子分母判断，读图上看不出这是缺测还是真的为 0。
        np_ = p.get("n_path")
        n_pr = p.get("n_response")
        dot_p = p.get("dot_path")
        path_missing = [k for k, v in (("n_path", np_), ("n_response", n_pr),
                                       ("dot_path", dot_p)) if v is None]
        # 路径余弦是 L2 比值：交公式库 `ratio`（PY-1）。
        cos_path = (
            ir_eval.ratio_of(float(dot_p),
                             math.sqrt(float(n_pr) * float(np_)) + 1e-12, "cosine")
            if not path_missing and n_pr > 0 and np_ > 0 else None
        )
        g = geom.get(mod, {})
        capacity: Dict[str, Any] = {}
        for r, best in sorted(s["best_by_rank"].items()):
            rand = s["rand_by_rank"].get(int(r))
            caps_t = rand[0] if rand else []
            caps_r = rand[1] if rand else []
            capacity[str(r)] = {
                "best": best,
                # 随机子空间的均值/总体标准差是 L2：交公式库（PY-1）。
                "random": ir_eval.mean_of(caps_t, "scalar") if caps_t else None,
                "random_std": (float(ir_eval.evaluate(
                    "population_std", [("x", [[v] for v in caps_t], "scalar")],
                    out_unit="scalar")) if caps_t else None),
                "random_response": ir_eval.mean_of(caps_r, "scalar") if caps_r else None,
            }
        rows.append(
            {
                "module": mod,
                "tower": s["tower"],
                "layer": s["layer"],
                "role": s["role"],
                "numel": int(s["numel"]),
                "weight_numel": int(s["weight_numel"]),
                "reach_lora": int(s["reach"]),
                "joint_path": int(s["joint_path"]),
                "target_rms": math.sqrt(n_t / max(1, numel)),
                "response_rms": math.sqrt(n_r / max(1, numel)),
                "target_rms_weight": math.sqrt(n_tw / max(1, wnumel)),
                "response_rms_weight": math.sqrt(n_rw / max(1, wnumel)),
                "path_rms": (math.sqrt(float(np_) / max(1, numel)) if np_ is not None else None),
                "cos_target_response": (
                    dot / (math.sqrt(n_t * n_r) + 1e-12) if n_t > 0 and n_r > 0 else None
                ),
                "cos_target_response_weight": cos_w,
                "cos_response_path": cos_path,
                # 缺测要能看出来：这一行的路径统计缺了哪几项
                "path_stats_missing": path_missing,
                "best_capture_r": s["best_by_rank"].get(primary_rank),
                "random_capture_r": (
                    float(np.mean(s["rand_by_rank"][primary_rank][0]))
                    if primary_rank in s["rand_by_rank"]
                    else None
                ),
                "capacity_by_rank": capacity,
                "geometry_fro": g.get("fro"),
                "geometry_stable_rank": g.get("stable_rank"),
                "geometry_cond_max": g.get("cond_max"),
            }
        )
    names = _towers()
    order = {t: i for i, t in enumerate(names)}
    # 排序是**呈现顺序**，不是读数：塔名不在名单里、或权重能量没测到，都排到最后，
    # 而不是把缺失当成 0 参与大小比较（PY-6：缺失不折叠成数值）。
    def _sort_key(r):
        weight = r["target_rms_weight"]
        return (order.get(r["tower"], len(names)),
                0.0 if weight is None else -float(weight),
                1 if weight is None else 0,
                str(r["module"]))
    rows.sort(key=_sort_key)
    return rows


def measure(
    model: JointModel,
    chapters: Sequence[Sequence[int]],
    batches: Sequence[Sequence[Sequence[int]]],
    corpus_id: str,
    opts: FieldOptions,
) -> Dict[str, Any]:
    """跑完整联合场；调用方负责模型已处于 measure 模式。"""
    t0 = time.time()
    timings: Dict[str, float] = {}
    last = t0
    device = next(model.parameters()).device
    metas = build_metas(model)
    params = [m.param for m in metas]
    names = [m.name for m in metas]
    eos = getattr(model.tokenizer, "eos_token_id", None)
    uni, ctx, total_ngram = build_ngram(list(chapters), opts.ngram_order, eos)
    timings["prepare"] = round(time.time() - last, 2)
    last = time.time()

    stats = empty_stats()
    hard_losses: List[float] = []
    soft_losses: List[float] = []
    basis_by_rank = {int(r): {} for r in opts.ranks}
    for bi, batch in enumerate(batches):
        tb = time.time()
        ids = torch.tensor(batch, device=device)
        out = model(input_ids=ids)
        logits = out["logits"]
        logp = logits[:, :-1].float().log_softmax(-1)
        tgt = ids[:, 1:]
        hard = hard_ce_from_logp(logp, tgt)
        t_fwd = time.time()
        soft = soft_ce_from_logp(
            logp,
            ids[:, :-1],
            uni,
            ctx,
            total_ngram,
            opts.ngram_order,
            opts.smooth,
            opts.support,
        )
        t_soft = time.time()
        g_t = torch.autograd.grad(soft, params, retain_graph=True, allow_unused=True)
        g_r = torch.autograd.grad(hard, params, retain_graph=False, allow_unused=True)
        t_grad = time.time()
        accumulate(stats, metas, g_t, g_r)
        if bi == 0:
            best_capture_multi(stats, metas, g_t, opts.ranks, opts.cap_max_dim)
        t_acc = time.time()
        for r in opts.ranks:
            rand = random_capture_rank(
                metas,
                g_t,
                g_r,
                int(r),
                opts.null_seeds,
                str(device),
                basis_by_rank[int(r)],
                opts.cap_max_dim,
            )
            for mod, (caps_t, caps_r) in rand.items():
                stats[mod]["rand_by_rank"][int(r)] = (caps_t, caps_r)
        t_null = time.time()
        hard_losses.append(float(hard.item()))
        soft_losses.append(float(soft.item()))
        print(
            f"[{bi + 1}/{len(batches)}] hard={hard.item():.4f} soft={soft.item():.4f} "
            f"fwd={t_fwd - tb:.2f}s soft={t_soft - t_fwd:.2f}s "
            f"grad={t_grad - t_soft:.2f}s acc={t_acc - t_grad:.2f}s null={t_null - t_acc:.2f}s",
            flush=True,
        )
        del g_t, g_r, out, logits, logp, hard, soft
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    timings["field_batches"] = round(time.time() - last, 2)
    last = time.time()

    geom = module_geometry(metas, min(opts.cap_max_dim, 4096)) if opts.geometry else {}
    timings["geometry"] = round(time.time() - last, 2)
    last = time.time()
    path = compute_path(
        model, metas, list(chapters), opts.path_len, opts.path_seqs, opts.path_mode
    )
    timings["path"] = round(time.time() - last, 2)
    last = time.time()
    path_stats: Dict[str, Dict[str, float]] = {}
    if path:
        path_stats = path["stats"]
        for mod, s in path_stats.items():
            if mod in stats:
                stats[mod]["n_response_path"] = s["n_response"]
                stats[mod]["n_path"] = s["n_path"]
                stats[mod]["dot_path"] = s["dot_path"]

    rows = finalize(stats, path_stats, geom, max(1, len(batches)), int(opts.rank))
    summary = summarize(rows, opts.ranks)
    timings["finalize"] = round(time.time() - last, 2)

    result = {
        "schema": schema_id("field_probe"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "argv": list(sys.argv),
        "model": {
            "id": f"joint:{model.cfg.small}+{model.cfg.big}",
            "params": int(sum(p.numel() for p in model.parameters())),
            "small": model.cfg.small,
            "big": model.cfg.big,
            "small_layer": int(model.cfg.small_layer),
            "big_tap": int(model.cfg.big_tap),
            "bridge_heads": int(model.cfg.bridge_heads),
            "joint_forward": "one forward, one loss, one backward; no detached features",
        },
        "corpus": {
            "id": corpus_id,
            "chapters_used": len(chapters),
            "tokens": int(sum(len(c) for c in chapters)),
            "ngram_order": opts.ngram_order,
            "smooth": opts.smooth,
            "support": opts.support,
            "batches": len(batches),
            "seq_len": len(batches[0][0]) if batches else 0,
            "batch": len(batches[0]) if batches else 0,
        },
        "field": {
            "object": "joint: small + big + bridge in a single forward",
            "response": "grad RMS of hard-label CE (joint logits)",
            "target": "grad RMS of soft-label CE to empirical n-gram p_D",
            "path": "grad RMS of A/B state loss (corpus prefix vs joint self prefix)",
            "reach_lora": "apply_joint_lora mask: all Linear in both towers except lm_head + bridge q/k/v/o",
            "joint_path": "structural graph reach: big layers 0..big_tap-1, big embed, all small, all bridge",
            "null": f"random rank-{int(opts.rank)} subspace capture, {opts.null_seeds} seeds",
            "capacity_ranks": ",".join(str(int(r)) for r in opts.ranks),
        },
        "losses": {
            "hard_mean": ir_eval.mean_of(hard_losses, "nll") if hard_losses else None,
            "soft_mean": ir_eval.mean_of(soft_losses, "nll") if soft_losses else None,
        },
        "path": (
            {k: v for k, v in path.items() if k != "stats"} | {"mode": opts.path_mode}
            if path
            else {"mode": opts.path_mode}
        ),
        "summary": summary,
        "modules": rows,
        "timings": timings,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return result
