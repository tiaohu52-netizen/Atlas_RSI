"""atlas_runtime.probes.attn_flow -- **注意力流**探针的 **L1 读数**（逐 query → key 的边）

**它补的是什么**：`attn.*` 只给逐层的投影读数，画不出「某个 query 位置把注意力射向
**哪些** key 位置、权重多大」。本探针把**边**这条问题保留下来 —— 但按设计 §3.2 PY-1，
边不是 Python 算出来的：`top-k`、权重、捕获质量、截断质量、熵都是**注意力分布的函数**
（L2），必须由 IR 求值。这里交出的是那条推导**唯一需要的输入**：
一次真实前向上读到的 q / k / v、模块自己的输出、查询位置、以及请求指定的 k。

**复用 A 的机制，不重写数学**（probes/attention.py）：
  · 规格反推（heads / kv_heads / head_dim / scale / q+gate 合并 / qk_norm）→ `_derive_spec`
  · 被评测位置的取法（evaluated 帧）→ `AttentionProbe._frame`
  · 读 q/k/v 的钩子结构 → 同上；qk_norm 存在时读**该模块自己的输出**
  · 旋转位置嵌入不再在 Python 里施加（那是模型的算术）：cos/sin 作为读数交出，
    旋转本身记 `needs_formula: rope_rotate`

**三类字段分开落 bundle**（离散身份与连续量绝不混在同一条聚合路径里）：
  · 离散身份（整数）：`sample_id` / `query_rows`(meta) / `layer` /
    `attnflow.query_positions`（key 的绝对位置）/ `attnflow.topk`（请求要的边数）
  · 连续量（L1 张量读数）：q / k / v / 模块输出
  · 元数据：`position_frame` / `seq_len` / `n_query_positions` / 跳过的模块与原因

**跨样本不混平均**：读数带 `meta.aggregation_scope = "per_sample"` ⇒
`jobs.Aggregator` 逐样本留存，绝不按展平下标跨样本求均值（哪条样本的哪个位置是身份）。

**没有数据就不出数**：角色不存在、规格推不出、被评测位置为空、该层前向没被调到
⇒ 都不产出 bundle（不写假值、不写 0）。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


from ..contract import Axis, Caliber
from .attention import (AttentionProbe, _as_cos_sin, _bin_budget, _bin_edges, _derive_spec,
                        _looks_rotary)
from .base import Probe, ProbeContext

DEFAULT_TOPK = 8     # 每层每 query 取多少条边（请求未指定时的**口径**，写进 caliber）

# 逐样本记录的聚合口径标记：jobs.Aggregator 见到它就对这份 bundle **逐样本留存**。
PER_SAMPLE_SCOPE = "per_sample"


def _ir_maps() -> Tuple[Dict[str, str], Dict[str, str]]:
    """边这条问题的**推导归属**：L2 全部在 IR / 待补公式，Python 不再算。"""
    formulas = {"attention_distribution": "atlas.attn(q, k, scale)",
                "entropy": "atlas.attn_entropy_mean(q, k, scale)",
                "edge_weights": "atlas.attn 之后按名次取边（gather + argmax）"}
    needs = {"topk_edges": "按分布取前 k 个 key：argmax 已是算子，排序/名次还没有分发公式",
             "edge_mass": "top-k 权重求和：`sort_desc` 只支持秩 1 载荷，而每条 query 的分布是矩阵的"
                          "一行 ⇒ 缺的是**沿一条轴**排序（秩 ≥2），不是「没有排序」",
             "tail_mass": "1 − 捕获质量：跟 edge_mass 同一条阻塞（有了 top-k 质量就是减法）",
             "self_consistency_cos": "重算注意力过 o 投影再与模块输出比余弦：attn + contract + cos",
             "rotation_pre": "q/k 的位置旋转要在 IR 上写（索引 + 乘加），还没有分发公式",
             "head_mean": "边权重取头均值：需要 mean(head) 与 attn 复合"}
    return formulas, needs


class AttnFlowProbe(Probe):
    """注意力流的**输入读数**探针（边与熵由 IR 产出）。"""

    key = "attnflow"
    needs_roles = ("attention-like",)
    unit = "scalar"

    # ---- 口径 ----
    def _cal(self, b, n: int, aggregation: str) -> Caliber:
        return Caliber(estimator="atlas_runtime.probes.attn_flow",
                       rowset=b.extra.get("rowset", "?"), n=int(n),
                       aggregation=aggregation, scope=b.extra.get("scope", "n/a"),
                       extra={"level": "l1", "source_dtype": "float32"})

    # ================================================================= 主流程
    def collect(self, ctx: ProbeContext) -> List:
        import numpy as np
        import torch
        b, model, dev = ctx.batch, ctx.model, ctx.device
        ids = b.input_ids.to(dev)
        mods = dict(model.named_modules())
        cfg = dict(ctx.manifest.get("config") or {})
        topk = int(b.extra.get("attnflow_topk") or DEFAULT_TOPK)
        frame = str(b.extra.get("attn_frame", "evaluated")).lower()
        if frame not in ("all", "evaluated"):
            frame = "evaluated"

        # ---- 1) 角色 → 模块 → 规格（推不出的跳过并记账，不猜、不编） ----
        names = list(ctx.module_names_of("attention-like"))
        specs: List[Dict[str, Any]] = []
        skipped: List[str] = []
        skip_reason: Dict[str, str] = {}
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
            return []                      # 没有可用的注意力层 ⇒ 不出数

        # ---- 2) 被评测的 query 位置（与 attention.py 的 evaluated 帧同一套） ----
        B, T = int(ids.shape[0]), int(ids.shape[1])
        n_bin, max_q_per_bin, bin_source = _bin_budget(b.extra)
        qpos, _qbins = AttentionProbe._frame(frame, b, dev, B, T,
                                             _bin_edges(T, n_bin), n_bin, max_q_per_bin)
        n_q_total = int(sum(int(p.numel()) for p in qpos))
        if n_q_total == 0:
            return []                      # 没有任何被评测位置 ⇒ 不出数

        # ---- 3) 挂钩：读 q/k/v（qk_norm 之后读它自己的输出）、模块输出、位置嵌入 ----
        caps: Dict[Tuple[str, str], torch.Tensor] = {}
        ropes: Dict[str, torch.Tensor] = {}
        rotary_out: Dict[str, torch.Tensor] = {}
        mod_out: Dict[str, torch.Tensor] = {}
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

        def _mk_out(name):
            def fn(mod, args, out):
                o = out
                if isinstance(o, (tuple, list)):
                    o = o[0] if o else None
                if torch.is_tensor(o) and name not in mod_out:   # 多次调用只取第一次
                    mod_out[name] = o.detach()
            return fn

        for sp in specs:
            for key in ("q", "k", "v"):
                handles.append(sp["proj"][key].register_forward_hook(_mk_cap(sp["name"], key)))
            for nkey in ("q_norm", "k_norm"):
                if sp.get(nkey) is not None:
                    handles.append(sp[nkey].register_forward_hook(_mk_cap(sp["name"], nkey)))
            handles.append(mods[sp["name"]].register_forward_pre_hook(_mk_rope_arg(sp["name"]),
                                                                     with_kwargs=True))
            handles.append(mods[sp["name"]].register_forward_hook(_mk_out(sp["name"])))
        for nm, m in model.named_modules():
            if _looks_rotary(m):
                handles.append(mods[nm].register_forward_hook(_mk_rotary(nm)))

        was_training = model.training
        model.eval()
        fwd_kw = dict(b.extra.get("model_forward_kwargs") or {})
        try:
            with torch.no_grad():
                try:
                    model(input_ids=ids, **fwd_kw)
                except TypeError:           # 模型不接受额外参数 ⇒ 退回裸调用
                    model(input_ids=ids)
        finally:
            for h in handles:
                h.remove()
            model.train(was_training)

        # ---- 4) 出 bundle：只有读数 ----
        shared_rope = list(rotary_out.values())[-1] if rotary_out else None
        keep: List[Dict[str, Any]] = []
        for sp in specs:
            if (sp["name"], "q") not in caps or sp["name"] not in mod_out:
                skip_reason[sp["name"]] = "layer_not_called"
                skipped.append(sp["name"])
                continue
            pair = ropes.get(sp["name"])
            if pair is None and shared_rope is not None:
                pair = shared_rope
            if pair is not None and int(pair[0].shape[-2]) != T:
                skip_reason[sp["name"]] = "rope_shape_mismatch"
                skipped.append(sp["name"])
                continue
            sp["rope_pair"] = pair
            keep.append(sp)
        specs = keep
        if not specs:
            return []

        layer_names = [sp["name"] for sp in specs]
        sel_q = qpos[0] if B == 1 else torch.cat(list(qpos))
        all_pos = torch.arange(T, device=dev)

        def _read(name: str, key: str, positions: torch.Tensor) -> Optional[np.ndarray]:
            t = caps.get((name, key))
            if t is None:
                return None
            return (t[0].detach().index_select(0, positions).to("cpu")
                    .to(torch.float32).numpy())

        def _read_normed(name: str, key: str, positions: torch.Tensor) -> Optional[np.ndarray]:
            """qk_norm 存在时读**该模块自己的输出**；读不到就整层跳过（不拿没归一的数冒充）。"""
            t = caps.get((name, key + "_norm"))
            if t is None:
                return None
            return (t[0].detach().index_select(0, positions).to("cpu")
                    .to(torch.float32).numpy())

        def _rows(key: str, positions: torch.Tensor, gated: bool) -> List[Optional[np.ndarray]]:
            rows = []
            for sp in specs:
                if gated and sp.get(key + "_norm") is not None:
                    rows.append(_read_normed(sp["name"], key, positions))
                else:
                    rows.append(_read(sp["name"], key, positions))
            return rows

        def _pad(arrs: List[Optional[np.ndarray]]) -> np.ndarray:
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

        q_mat = _pad(_rows("q", sel_q, True))
        k_mat = _pad(_rows("k", all_pos, True))
        v_mat = _pad(_rows("v", all_pos, False))
        o_mat = _pad([(mod_out[nm][0].detach().index_select(0, sel_q).to("cpu")
                       .to(torch.float32).numpy()) for nm in layer_names])

        q_labels: List[str] = []
        q_abs: List[int] = []
        q_row: List[int] = []
        for bi, p in enumerate(qpos):
            for v in p.detach().cpu().numpy().tolist():
                q_labels.append("r%d:p%d" % (bi, int(v)))
                q_abs.append(int(v))
                q_row.append(int(bi))

        formulas, needs = _ir_maps()
        common_meta = {
            "probe": "atlas_runtime.probes.attn_flow",
            "ir_level": "l1", "ir_doc": "ir/head_attention.json",
            "ir_formulas": formulas, "needs_formula": needs,
            "topk": topk,
            "position_frame": frame,
            "n_attention_modules": len(specs),
            "skipped_modules": sorted(set(skipped)),
            "skipped_reason": skip_reason,
            "n_query_positions": n_q_total,
            "query_positions": q_abs,
            "query_rows": q_row,
            "sample_id": b.sample_id,
            "batch_rows": B,
            "seq_len": T,
            "head_semantics": ("边权重应由**头均值注意力分布** p̄[q,s] 取前 k 个 key —— "
                               "该分布现在由 IR 的 atlas.attn 产出，本探针不再重算"),
            "spec": [{kk: sp[kk] for kk in ("name", "heads", "kv_heads", "head_dim",
                                           "scale", "scale_source", "gated_q", "qk_norm")}
                     for sp in specs],
            "note": ("top-k 边、权重、捕获/截断质量、熵与自洽余弦都是 L2 ⇒ 不在本探针产出；"
                     "这里交出的就是那条推导需要的全部输入（q/k/v/模块输出/查询位置/k）。"),
        }
        identity_note = ("离散身份：sample_id / batch_index(meta.query_rows) / layer / "
                         "query_position(query 轴标签 p 后缀) / rank(k 轴)；"
                         "attnflow.query_positions 的值是 key 的绝对位置")
        rec_agg = "per_sample(top%d_addresses_per_query)" % topk
        layer_axis = Axis("layer", layer_names)
        query_axis = Axis("query", q_labels)
        key_axis = Axis("key_position", list(range(T)))
        cal = self._cal(b, n_q_total, rec_agg)

        def _record(arr: np.ndarray, suffix: str, unit: str, meaning: str,
                    axes: Dict[str, Axis]) -> Any:
            return self.make(ctx, suffix, arr, kind="matrix", unit=unit, caliber=cal,
                             axes=axes,
                             meta=dict(common_meta, primary_axis="layer",
                                       aggregation_scope=PER_SAMPLE_SCOPE,
                                       identity_fields=identity_note,
                                       meaning=meaning))

        out: List = [
            _record(q_mat, "q", "scalar", "q 投影在被选查询位置上的读数",
                    {"layer": layer_axis, "query": query_axis,
                     "feature": Axis("feature", list(range(int(q_mat.shape[-1]))))}),
            _record(k_mat, "k", "scalar", "k 投影在全序列位置上的读数",
                    {"layer": layer_axis, "key": key_axis,
                     "feature": Axis("feature", list(range(int(k_mat.shape[-1]))))}),
            _record(v_mat, "v", "scalar", "v 投影在全序列位置上的读数",
                    {"layer": layer_axis, "key": key_axis,
                     "feature": Axis("feature", list(range(int(v_mat.shape[-1]))))}),
            _record(o_mat, "module_out", "scalar", "注意力模块自己的输出（自洽诊断的另一端）",
                    {"layer": layer_axis, "query": query_axis,
                     "feature": Axis("feature", list(range(int(o_mat.shape[-1]))))}),
            self.make(ctx, "query_positions", np.asarray(q_abs, dtype=np.int64),
                      kind="vector", unit="count",
                      caliber=self._cal(b, n_q_total, rec_agg),
                      axes={"query": query_axis},
                      meta=dict(common_meta, primary_axis="query",
                                aggregation_scope=PER_SAMPLE_SCOPE,
                                field_class="discrete_identity",
                                identity_fields=identity_note,
                                meaning="被读查询位置的绝对位置（整数身份，绝不参与平均）")),
            self.make(ctx, "topk", np.asarray([float(topk)], dtype=np.float64),
                      kind="vector", unit="count",
                      caliber=self._cal(b, 1, "none"),
                      axes={"param": Axis("param", ["topk"])},
                      meta=dict(common_meta, primary_axis="param",
                                meaning="请求要几条边 —— IR 推导的口径输入，不是算出来的量")),
            self.make(ctx, "spec", np.asarray(
                [[sp["heads"], sp["kv_heads"], sp["head_dim"], sp["scale"],
                  float(sp["gated_q"]), float(sp["qk_norm"])] for sp in specs],
                dtype=np.float64), kind="matrix", unit="table",
                      caliber=self._cal(b, n_q_total, "none"),
                      axes={"layer": layer_axis,
                            "field": Axis("field", ["heads", "kv_heads", "head_dim",
                                                   "scale", "gated_q", "qk_norm"])},
                      meta=dict(common_meta, primary_axis="layer",
                                note="head_dim/scale 是注意力分布公式的形状与口径输入")),
        ]
        pair = next((sp["rope_pair"] for sp in specs if sp.get("rope_pair") is not None), None)
        if pair is not None:
            for i, tensor in enumerate(pair):
                out.append(self.make(ctx, "rope_cos" if i == 0 else "rope_sin",
                                     tensor.detach().to("cpu").to(torch.float32)
                                     .reshape(-1, int(tensor.shape[-1])).numpy(),
                                     kind="matrix", unit="scalar",
                                     caliber=self._cal(b, T, "none"),
                                     axes={"position": Axis("position", list(range(T))),
                                           "feature": Axis("feature",
                                                           list(range(int(tensor.shape[-1]))))},
                                     meta=dict(common_meta, primary_axis="position",
                                               needs_formula={"rotation_pre":
                                                              needs["rotation_pre"]},
                                               meaning="模型自己算出的位置嵌入（旋转的输入）")))
        return out
