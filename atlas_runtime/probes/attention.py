"""atlas_runtime.probes.attention -- **角色化**注意力剖面的 **L1 读数**

**只认角色，不认名字**：模块清单来自 manifest['roles']['attention-like']，
代码里没有任何家族专属的模块名（只有 q/k/v/o 投影这种**结构签名**，
与 declaration 层判定 attention-like 时用的是同一套签名）。

规格（heads / kv_heads / head_dim / scale / 是否 q+gate 合并 / 是否有 qk_norm）
**从 config 与张量形状反推**；推不出来就跳过该模块并记账（不猜、不编）。

**这里不再有「重算注意力」**：设计 §3.2 PY-1 —— 注意力分布 p = softmax(q·kᵀ·scale)
是由已读到的 q/k 算出的量（不再访问模型就算得出来），是 L2；熵、段份额、自洽余弦
又是由 p 算出的 L2。本探针因此在一次真实前向上**只交出**：q / k / v 投影输出、
模型自己的位置嵌入（旋转的输入）、段标签、查询位置与位置 bin 边界。
分布与熵由 IR 文档用 `atlas.attn` / `atlas.attn_entropy_mean` 求值（Rust）；
段份额与分箱剖面还需要新公式 ⇒ 记在 `needs_formula` 里，问题与定义都保留。

产出 bundle（全部 L1）：
  attn.q / attn.k / attn.v   逐层投影输出（[layer, position, feature]）
  attn.rope_cos / rope_sin   模型自己算出的位置嵌入（旋转的输入，不是结果）
  attn.spec                  逐层结构规格表（含缩放因子口径）
  attn.query_positions       读到的是哪些查询位置
  attn.query_bins            每个查询位置落在哪个位置 bin
  attn.bin_edges             位置 bin 边界（整数分箱事实）
  attn.seg_ids               逐位置段 id（请求里的输入事实）
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas_runtime.py_discipline import declared

from typing import Any, Dict, List, Optional, Tuple


from ..contract import Axis, Caliber
from .base import Probe, ProbeContext, with_value_dtype

#: 位置 bin 数与每 bin 的抽样上限：**地址预算**（读哪些位置），不是数值护栏。
#: 请求可以覆盖（``batch.extra['attn']``）；用了缺省值必须记进口径（``bin_budget_source``），
#: 因为「分 12 箱」本身就是这条读数的口径（PY-6 / PY-9）。
NBIN = 12
MAX_Q_PER_BIN = 64


def _bin_budget(batch_extra: Dict[str, Any]) -> Tuple[int, int, str]:
    """请求给的 bin 口径（n_bin, max_q_per_bin, 来源）；没给就用登记的缺省并**写明**。"""
    cfg = batch_extra.get("attn") or {}
    n_bin = cfg.get("n_bin")
    per_bin = cfg.get("max_q_per_bin")
    source = "request" if (n_bin is not None or per_bin is not None) else "probe_default"
    return (int(n_bin if n_bin is not None else NBIN),
            int(per_bin if per_bin is not None else MAX_Q_PER_BIN), source)

# 投影子模块的**结构签名**候选名（不含任何家族专属记号）
_PROJ = declared('attention._PROJ')


# --------------------------------------------------------------------- 位置 bin
def _bin_edges(T: int, n_bin: int) -> np.ndarray:
    """整数分箱边界 edges = arange(n_bin+1)*T//n_bin（按**绝对位置**切段）。

    这是**地址选择**（读哪些位置），不是模型读数上的算术；bin 数来自口径
    （``_bin_budget``），等权平均这一步本身留给 IR 的聚合口径。
    """
    import numpy as np
    return (np.arange(n_bin + 1) * int(T)) // n_bin


def _bin_of(edges: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """绝对位置 → bin 下标。"""
    import numpy as np
    return np.searchsorted(edges, pos, side="right") - 1


# --------------------------------------------------------------------- 规格反推
def _find_proj(mod: nn.Module, key: str) -> Optional[nn.Module]:
    """在模块自身（及其子树）里按结构签名找投影子模块。"""
    import torch.nn as nn
    for a in _PROJ[key]:
        sub = getattr(mod, a, None)
        if isinstance(sub, nn.Module):
            return sub
    for nm, sub in mod.named_modules():
        if nm and nm.rsplit(".", 1)[-1] in _PROJ[key]:
            return sub
    return None


def _find_norm(mod: nn.Module, key: str) -> Optional[nn.Module]:
    """qk_norm：q_norm / k_norm（对 head_dim 做归一的那一对）。"""
    import torch.nn as nn
    for a in (key + "_norm", key + "Norm"):
        sub = getattr(mod, a, None)
        if isinstance(sub, nn.Module):
            return sub
    return None


def _looks_rotary(m: nn.Module) -> bool:
    """按**类名结构签名**认旋转位置嵌入模块（不认家族名）。"""
    cls = type(m).__name__.lower()
    return "rotary" in cls or "rope" in cls


def _pick_layout(q_out: int, o_in: Optional[int], kv: int, hd: int,
                 heads_cfg: Optional[int]) -> Tuple[Optional[int], bool]:
    """在（头数, 是否 q+gate 合并）的候选里挑**形状自洽**的那一个。

    q_out = heads*hd（普通）或 2*heads*hd（q 与 gate 拼接）
    o_in  = heads*hd（若存在 o 投影）⇒ 头数错配时会被否掉
    """
    cands: List[int] = []
    if heads_cfg:
        cands.append(int(heads_cfg))
    if hd > 0:
        if q_out % hd == 0:
            cands.append(q_out // hd)
        if q_out % (2 * hd) == 0:
            cands.append(q_out // (2 * hd))
    for h in cands:
        if h <= 0 or h % kv:
            continue
        for gated in (False, True):
            if q_out != h * hd * (2 if gated else 1):
                continue
            if o_in is not None and o_in != h * hd:
                continue
            return h, gated
    return None, False


def _derive_spec(mod: nn.Module, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """从 config + 形状反推 attention 规格。

    约束：k_out == kv*hd；q_out == heads*hd 或 2*heads*hd；o_in == heads*hd。
    对不上 ⇒ ok=False（跳过该模块，不猜）。
    缩放因子只**读**模型自己的 `scaling`；读不到就给 NaN 并记 `scale_source` ——
    它现在是 `atlas.attn` 的口径输入，Python 不再按 head_dim 自己开方（PY-1 / PY-6）。
    """
    sp: Dict[str, Any] = {"ok": False, "reason": "unknown", "heads": 0, "kv_heads": 0,
                          "head_dim": 0, "scale": float("nan"), "gated_q": False,
                          "qk_norm": False, "rope": "absent", "proj": {}}
    for k in ("q", "k", "v"):
        p = _find_proj(mod, k)
        if p is None:
            sp["reason"] = "missing_%s_proj" % k
            return sp
        sp["proj"][k] = p
    qp, kp = sp["proj"]["q"], sp["proj"]["k"]
    q_out, k_out, hidden = qp.out_features, kp.out_features, qp.in_features
    op = _find_proj(mod, "o")
    o_in = op.in_features if op is not None else None

    heads = cfg.get("num_attention_heads") or None
    kv = cfg.get("num_key_value_heads") or None
    hd = cfg.get("head_dim") or None
    if not hd and heads and hidden:
        hd = hidden // heads
    if kv and hd and k_out % kv == 0 and k_out // kv != hd:
        hd = k_out // kv                 # 形状反证：config 头维对不上时以张量形状为准
    if not kv and hd and k_out % hd == 0:
        kv = k_out // hd                 # k 投影输出 = kv*hd
    if not heads and o_in and hd:
        heads = o_in // hd
    if not (heads and kv and hd):
        sp["reason"] = "heads_kv_dim_unknown"
        return sp
    if k_out != kv * hd:
        sp["reason"] = "k_shape_mismatch"
        return sp
    h, gated = _pick_layout(q_out, o_in, int(kv), int(hd), heads)
    if h is None:
        sp["reason"] = "q_shape_mismatch"
        return sp

    scale = getattr(mod, "scaling", None)
    scale_known = isinstance(scale, (int, float)) and not isinstance(scale, bool)
    qn, kn = _find_norm(mod, "q"), _find_norm(mod, "k")
    sp.update(ok=True, reason="", heads=int(h), kv_heads=int(kv), head_dim=int(hd),
              scale=float(scale) if scale_known else float("nan"),
              scale_source="model_attribute" if scale_known else "needs_input",
              gated_q=bool(gated),
              qk_norm=bool(qn is not None or kn is not None),
              q_norm=qn, k_norm=kn, o_proj=op, has_o=op is not None)
    return sp


def _as_cos_sin(obj: Any) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """把捕获到的位置嵌入归一成 (cos, sin)；认不出就返回 None（不猜）。"""
    import torch
    if isinstance(obj, (tuple, list)) and len(obj) == 2 \
            and all(torch.is_tensor(t) for t in obj):
        return obj[0], obj[1]
    return None


def _ir_maps() -> Tuple[Dict[str, str], Dict[str, str]]:
    """读数 ⇒ IR 计算。写在函数里而不是模块级：模块级的「名字→算子」字典
    就是 PY-4 禁止的第二张算子表；这里的内容只是**读数到 IR 文档的引用**。"""
    formulas = {"attention_distribution": "atlas.attn(q, k, scale)",
                "entropy": "atlas.attn_entropy_mean(q, k, scale)（沿 key 求熵、沿 query 取均值）",
                "head_mean": "mean(attn, head)"}
    needs = {"seg_share": "段份额的公式已分发（atlas.segment_share），这里缺的是「一次给出全部段」"
                           "的 map-over-axis（阶段 5）⇒ 现在要逐段实例化",
             "seg_layer": "同上（逐层）：每层一个节点，层轴归约要 rank≥2 的带轴消费",
             "seg_bin": "同上，再按位置 bin 等权平均（bin 边界已作为读数交出）；"
                        "单 bin 的质量就是 atlas.attn_mass_within / atlas.segment_share",
             "self_consistency_cos": "重算注意力过 o 投影后与模块输出比余弦：需要 attn + contract + cos",
             "topk_edges": "top-k 边要按分布排序：排序内核 `sort_desc` 已分发，但它只支持秩 1 载荷，"
                           "而每 query 一行是矩阵 ⇒ 缺的是沿一条轴排序（秩 ≥2）；"
                           "名次取元素本身已可写（见 ir/probe_spectral_geometry.json 的 spectral_gap）"}
    return formulas, needs


# --------------------------------------------------------------------- 探针
class AttentionProbe(Probe):
    key = "attn"
    needs_roles = ("attention-like",)
    unit = "scalar"

    # ---- 口径 ----
    def _cal(self, b, n: int, aggregation: str) -> Caliber:
        return Caliber(estimator="atlas_runtime.probes.attention",
                       rowset=b.extra.get("rowset", "?"), n=int(n),
                       aggregation=aggregation, scope=b.extra.get("scope", "n/a"),
                       extra={"level": "l1"})

    def collect(self, ctx: ProbeContext) -> List:
        import numpy as np
        import torch
        b, model, dev = ctx.batch, ctx.model, ctx.device
        ids = b.input_ids.to(dev)
        mods = dict(model.named_modules())
        cfg = dict(ctx.manifest.get("config") or {})
        frame = str(b.extra.get("attn_frame", "all")).lower()
        if frame not in ("all", "evaluated"):
            frame = "all"

        # ---- 角色 → 模块 → 规格（推不出的跳过并记账，不猜、不编） ----
        names = list(ctx.module_names_of("attention-like"))
        specs, skipped, skip_reason = [], [], {}
        for nm in names:
            m = mods.get(nm)
            sp = _derive_spec(m, cfg) if m is not None else {"ok": False, "reason": "module_not_found"}
            if sp.get("ok"):
                sp["name"] = nm
                specs.append(sp)
            else:
                skipped.append(nm)
                skip_reason[nm] = sp.get("reason", "unknown")
        if not specs:
            return []

        # ---- 挂钩：读 q/k/v 投影（qk_norm 存在时读**它自己的输出**）与位置嵌入 ----
        caps: Dict[Tuple[str, str], torch.Tensor] = {}
        ropes: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        rotary_out: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        handles = []

        def _mk_cap(name, key):
            def fn(mod, inp, out):
                caps[(name, key)] = out.detach()
            return fn

        def _mk_rope_arg(name):
            def fn(mod, args, kwargs):
                pe = kwargs.get("position_embeddings")
                if pe is None:
                    for a in args[1:]:
                        cs = _as_cos_sin(a)
                        if cs is not None:
                            pe = a
                            break
                cs = _as_cos_sin(pe)
                if cs is not None:
                    ropes[name] = cs
            return fn

        def _mk_rotary(nm):
            def fn(mod, args, out):
                cs = _as_cos_sin(out)
                if cs is not None:
                    rotary_out[nm] = cs
            return fn

        for sp in specs:
            for key in ("q", "k", "v"):
                handles.append(sp["proj"][key].register_forward_hook(_mk_cap(sp["name"], key)))
            for nkey in ("q_norm", "k_norm"):
                if sp.get(nkey) is not None:
                    handles.append(sp[nkey].register_forward_hook(_mk_cap(sp["name"], nkey)))
            handles.append(mods[sp["name"]].register_forward_pre_hook(_mk_rope_arg(sp["name"]),
                                                                     with_kwargs=True))
        rotary_names = [nm for nm, m in model.named_modules() if _looks_rotary(m)]
        for nm in rotary_names:
            handles.append(mods[nm].register_forward_hook(_mk_rotary(nm)))

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                model(input_ids=ids)
        finally:
            for h in handles:
                h.remove()
            model.train(was_training)

        B, T = int(ids.shape[0]), int(ids.shape[1])

        # ---- 有旋转嵌入模块却读不到 ⇒ 该层跳过（不拿没旋转的读数充数） ----
        shared_rope = list(rotary_out.values())[-1] if rotary_out else None
        keep: List[Dict[str, Any]] = []
        for sp in specs:
            nm = sp["name"]
            pair, src = ropes.get(nm), "position_embeddings"
            if pair is None and shared_rope is not None:
                pair, src = shared_rope, "rotary_module"
            if pair is not None:
                if int(pair[0].shape[-2]) != T:
                    skip_reason[nm] = "rope_shape_mismatch"
                    skipped.append(nm)
                    continue
                sp["rope"] = src
                sp["rope_pair"] = pair
                keep.append(sp)
            elif rotary_names:
                skip_reason[nm] = "rope_unavailable"
                skipped.append(nm)
            else:
                sp["rope"] = "absent"
                sp["rope_pair"] = None
                keep.append(sp)
        specs = keep
        if not specs:
            return []

        # ---- 查询位置 + 所属 bin（地址选择，不是算术）----
        n_bin, max_q_per_bin, bin_source = _bin_budget(b.extra)
        edges = _bin_edges(T, n_bin)
        qpos, qbins = self._frame(frame, b, dev, B, T, edges, n_bin, max_q_per_bin)

        layer_labels = [sp["name"] for sp in specs]
        n_q = int(sum(int(p.numel()) for p in qpos))
        sel_q = qpos[0] if B == 1 else torch.cat(list(qpos))
        all_pos = torch.arange(T, device=dev)

        def _read(sp: Dict[str, Any], key: str, positions: torch.Tensor):
            t = caps.get((sp["name"], key))
            if sp.get(key + "_norm") is not None:
                t = caps.get((sp["name"], key + "_norm"))
            if t is None:
                return None
            return (t[0].detach().index_select(0, positions).to("cpu")
                    .to(torch.float32).numpy())

        q_rows = [_read(sp, "q", sel_q) for sp in specs]
        k_rows = [_read(sp, "k", all_pos) for sp in specs]
        v_rows = [_read(sp, "v", all_pos) for sp in specs]

        def _pad(arrs: List[Optional[np.ndarray]]):
            """逐层读数叠成 [layer, position, feature]；某层没读到 ⇒ 整层 NaN（不补 0）。"""
            got = [a for a in arrs if a is not None]
            if not got:
                return np.full((len(arrs), 0, 0), np.nan, dtype=np.float64)
            n_feat = max(int(a.shape[-1]) for a in got)
            n_row = max(int(a.shape[0]) for a in got)
            mat = np.full((len(arrs), n_row, n_feat), np.nan, dtype=np.float64)
            for i, a in enumerate(arrs):
                if a is None:
                    continue
                mat[i, :a.shape[0], :a.shape[1]] = a
            return mat

        q_mat, k_mat, v_mat = _pad(q_rows), _pad(k_rows), _pad(v_rows)
        spec_mat = np.asarray(
            [[sp["heads"], sp["kv_heads"], sp["head_dim"], sp["scale"],
              float(sp["gated_q"]), float(sp["qk_norm"])] for sp in specs],
            dtype=np.float64)
        qpos_mat = (np.concatenate([p.detach().cpu().numpy() for p in qpos])
                    if qpos else np.zeros(0, dtype=np.int64)).astype(np.int64)
        qbins_mat = qbins.astype(np.int64)
        edges_mat = edges.astype(np.int64)
        formulas, needs = _ir_maps()
        common_meta = {"ir_level": "l1",
                       "ir_docs_from": "ir/ir_docs_by_probe.json#attn",
                       "ir_formulas": formulas, "needs_formula": needs,
                       "n_attention_modules": len(specs), "skipped_modules": skipped,
                       "skipped_reason": skip_reason,
                       "n_bin": n_bin, "max_q_per_bin": max_q_per_bin,
                       "bin_budget_source": bin_source,
                       "segments": list(b.seg_names or []),
                       "position_frame": frame, "n_query_positions": n_q, "seq_len": T,
                       "spec": [{kk: sp[kk] for kk in
                                 ("name", "heads", "kv_heads", "head_dim", "scale",
                                  "scale_source", "gated_q", "qk_norm", "rope")}
                                for sp in specs]}
        layer_axis = Axis("layer", layer_labels)
        cal = self._cal(b, n_q, "none")

        out: List = [
            self.make(ctx, "q", q_mat, kind="matrix", unit="scalar",
                      caliber=with_value_dtype(cal, q_mat),
                      axes={"layer": layer_axis,
                            "query_position": Axis("query_position",
                                                   list(range(int(q_mat.shape[1]))))},
                      meta=dict(common_meta, primary_axis="layer",
                                meaning="q 投影的读数（有 qk_norm 时读该模块自己的输出）")),
            self.make(ctx, "k", k_mat, kind="matrix", unit="scalar",
                      caliber=with_value_dtype(cal, k_mat),
                      axes={"layer": layer_axis, "key_position": Axis("key_position",
                                                                      list(range(T)))},
                      meta=dict(common_meta, primary_axis="layer",
                                meaning="k 投影在全序列位置上的读数")),
            self.make(ctx, "v", v_mat, kind="matrix", unit="scalar",
                      caliber=with_value_dtype(cal, v_mat),
                      axes={"layer": layer_axis, "key_position": Axis("key_position",
                                                                      list(range(T)))},
                      meta=dict(common_meta, primary_axis="layer",
                                meaning="v 投影在全序列位置上的读数")),
            self.make(ctx, "spec", spec_mat, kind="matrix", unit="table",
                      caliber=with_value_dtype(cal, spec_mat),
                      axes={"layer": layer_axis,
                            "field": Axis("field", ["heads", "kv_heads", "head_dim",
                                                   "scale", "gated_q", "qk_norm"])},
                      meta=dict(common_meta, primary_axis="layer",
                                note="scale 是注意力分布公式的口径输入；scale_source "
                                     "说清它是读来的还是待请求给的")),
            self.make(ctx, "query_positions", qpos_mat,
                      kind="vector", unit="count", caliber=with_value_dtype(cal, qpos_mat),
                      axes={"sample_query": Axis("sample_query", list(range(n_q)))},
                      meta=dict(common_meta, primary_axis="sample_query",
                                meaning="读到的查询位置在原序列里的位置（地址）")),
            self.make(ctx, "query_bins", qbins_mat, kind="vector", unit="count",
                      caliber=with_value_dtype(cal, qbins_mat),
                      axes={"sample_query": Axis("sample_query",
                                                 list(range(int(qbins_mat.shape[0]))))},
                      meta=dict(common_meta, primary_axis="sample_query",
                                meaning="每个被读查询位置落在哪个 bin（分箱事实）")),
            self.make(ctx, "bin_edges", edges_mat, kind="vector", unit="count",
                      caliber=with_value_dtype(cal, edges_mat),
                      axes={"bin_edge": Axis("bin_edge", list(range(n_bin + 1)))},
                      meta=dict(common_meta, primary_axis="bin_edge",
                                meaning="位置 bin 的边界（整数；bin 等权平均是 IR 的聚合口径）")),
        ]

        pair = next((sp["rope_pair"] for sp in specs if sp.get("rope_pair") is not None), None)
        if pair is not None:
            for i, tensor in enumerate(pair):
                rope_arr = (tensor.detach().to("cpu").to(torch.float32)
                            .reshape(-1, int(tensor.shape[-1])).numpy())
                out.append(self.make(ctx, "rope_cos" if i == 0 else "rope_sin",
                                     rope_arr,
                                     kind="matrix", unit="scalar",
                                     caliber=with_value_dtype(self._cal(b, T, "none"), rope_arr),
                                     axes={"position": Axis("position", list(range(T))),
                                           "feature": Axis("feature",
                                                           list(range(int(tensor.shape[-1]))))},
                                     meta=dict(common_meta, primary_axis="position",
                                               meaning="模型自己算出的位置嵌入（旋转的输入）")))

        if b.seg_ids is not None and b.seg_names:
            seg_flat = b.seg_ids.to("cpu").to(torch.int64).reshape(-1)
            out.append(self.make(ctx, "seg_ids", seg_flat.numpy(), kind="vector", unit="index",
                                 caliber=with_value_dtype(
                                     self._cal(b, int(seg_flat.shape[0]), "none"),
                                     seg_flat.numpy()),
                                 axes={"position": Axis("position",
                                                        list(range(int(seg_flat.shape[0]))))},
                                 meta=dict(common_meta, primary_axis="position",
                                           segment_names=list(b.seg_names),
                                           meaning="逐位置段 id（请求里的输入事实）")))
        return out

    # ---- 位置框架：全序列（bin 内均匀抽样） 或 只算被评测行 ----
    @staticmethod
    def _frame(frame: str, b, dev, B: int, T: int, edges: np.ndarray,
               n_bin: int, max_q_per_bin: int):
        """返回（每行的查询位置张量, 所有行的 bin 下标）。"""
        import numpy as np
        import torch
        qpos: List[torch.Tensor] = []
        qbins: List[np.ndarray] = []
        if frame == "evaluated":
            tgt = b.target_ids.to(dev)
            for bi in range(B):
                ok = torch.zeros(T, dtype=torch.bool, device=dev)
                ok[: T - 1] = (tgt[bi, 1:] >= 0)
                if b.positions is not None:
                    ok[: T - 1] = ok[: T - 1] & b.positions.to(dev)[bi, 1:].bool()
                p = torch.nonzero(ok, as_tuple=False).squeeze(-1)
                qpos.append(p)
                qbins.append(_bin_of(edges, p.detach().cpu().numpy()))
        else:
            for bi in range(B):
                sel = []
                for i in range(n_bin):
                    lo, hi = int(edges[i]), int(edges[i + 1])
                    if hi <= lo:
                        continue
                    step = max(1, -(-(hi - lo) // max_q_per_bin))   # bin 内均匀抽样
                    sel.append(torch.arange(lo, hi, step, device=dev))
                p = torch.cat(sel) if sel else torch.zeros(0, dtype=torch.long, device=dev)
                qpos.append(p)
                qbins.append(_bin_of(edges, p.detach().cpu().numpy()))
        allb = np.concatenate(qbins) if qbins else np.zeros(0, dtype=np.int64)
        return qpos, allb
