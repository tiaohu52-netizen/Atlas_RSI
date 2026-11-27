"""atlas_runtime.probes.inner -- **模型内部的两面**：逐层表示几何 + 逐头几何（只出 L1 读数）

前面几个探针量的是「模型对输入/对挂载物的反应」。这一组读的是**模型自己内部**：
  * 每个深度的**表示**（块的进 / 出激活）；
  * 每个**注意力头**的 q / k / v 投影输出与位置嵌入。

设计 §3.2 PY-1：挤在几个方向上、还剩多少原来的成分、头看多远 —— 这些是**由读数算出
的量**（余弦、特征值谱、熵、加权距离），全部搬到 IR 上由 Rust 求值。
本文件因此不再有任何 `_cos_rows` / `eigvalsh` / `pca_lowrank` / softmax 重算。

**只认角色，不认名字**：块（层）由 manifest 的角色模块名推出（角色模块的父模块就是块），
注意力规格由**结构签名**（q/k/v/o 投影 + 张量形状）反推，推不出就跳过并记账。

口径：
  * 逐层表示几何在**被评测位置**上读（位置集合写进 caliber；样本不够时退化为整窗并记账）。
  * 抽样位置数、最多查询位置数都来自请求 / 批次 ⇒ 是口径，不是代码里的常量。

产出 bundle（全部 L1）：
  inner.layer_in        逐块 进入块的激活   [block, position, feature]
  inner.layer_out       逐块 离开块的激活   [block, position, feature]
  inner.position_index  读到的是哪些位置    [position]
  inner.token_rows      这些位置的 token 词向量行（embedding 地址读出）
  inner.input_tokens    这些位置的 token id
  head.q / head.k / head.v   逐层投影输出（头维由 spec 表说明，不在此重排）
  head.rope_cos / head.rope_sin  模型自己算出的位置嵌入
  head.spec             逐层结构规格表（头数 / kv 头数 / 头维 / 是否 q+gate / 是否 qk_norm）
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple


from ..contract import Axis, Caliber
from .attention import _as_cos_sin, _derive_spec, _looks_rotary
from .base import Probe, ProbeContext, with_value_dtype

# ---- 抽样规模（地址预算；请求可覆盖，见 batch.extra）----
DEFAULT_SUB_POS = 16           # 跨层比较时每层读多少个位置
DEFAULT_MIN_POS = 32           # 至少要读多少个位置，不够就用整窗并记账
DEFAULT_MAX_Q = 256            # 逐头几何最多读多少个查询位置

# ---- 已迁到 IR 的 L2 量：公式名在 crates/atlas-formula/formulas/model_math.atlas ----
# 写在函数里而不是模块级：模块级的「名字→算子」字典就是 PY-4 禁止的第二张算子表；
# 这里的内容只是**读数到 IR 文档的引用**，随 IR 文档一同演化。
def _ir_maps() -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    representation = {
        "mean_norm": "norm(layer_out, feature) 再 mean(position)",
        "anisotropy": "‖mean(layer_out, position)‖ / mean(‖行‖) —— mean + norm 公式",
        "carry": "atlas.cos_matrix(层进, 层出) 的对角均值",
        "drift": "atlas.cos_matrix(相邻层的层出)",
        "token_cos": "atlas.cos_matrix(layer_out, token_rows)",
        # 内核 `eigvalsh`（Jacobi）补上后，谱参与比就是数据：Gram → 归一谱 → exp(熵)。
        # 它与坐标能量有效份数（coordinate_energy_effective_count）是两个量，互不顶替。
        "effective_rank": "atlas.gram 之后 atlas.spectral_participation_ratio"
                          "（ir/probe_spectral_geometry.json）",
        "top2_share": "atlas.sorted_spectrum 之后 atlas.top2_spectral_share(e, first, second)",
        "spectral_gap": "atlas.sorted_spectrum 之后 atlas.spectral_gap(e, first, second)",
    }
    head = {
        "entropy": "atlas.attn_entropy_mean(q, k, scale)（沿 key 求熵、沿 query 取均值）",
        "attention_distribution": "atlas.attn(q, k, scale)",
        # 分布是上游 `atlas.attn` 的**节点输出**，距离与阈值作为带单位的输入进来：
        # 图上串两个节点就够了，不需要把两条公式复合成一条（复合还要求命名轴一致）。
        "head_reach": "atlas.attn_distance_mean(p, distance)",
        "head_local_mass": "atlas.attn_mass_within(p, distance, limit)",
    }
    needs = {
        "rotation_pre": "q/k 的位置旋转要在 IR 上写（索引 + 乘加），还没有分发公式",
        "head_profile": "距离分箱剖面：单段质量已有 atlas.attn_mass_within / atlas.segment_share，"
                        "缺的是「一次给出全部分箱」的 map-over-axis（阶段 5）⇒ 现在要逐 bin 实例化",
        "head_output_share": "逐头输出能量份额：缩并成 Gram 这一步已有 atlas.gram，"
                             "剩下要的是把 o_proj 的逐头载荷作为 L1 读数交出",
        "token_specificity": "相对随机 token 基线的比值：需要 cos_matrix + ratio",
    }
    return representation, head, needs


# --------------------------------------------------------------------- 块（层）推导
def _layer_index(name: str) -> Optional[int]:
    m = name.rsplit(".", 1)
    try:
        return int(m[1]) if len(m) == 2 else None
    except ValueError:
        return None


#: 排序哨兵：**不是层号**，只让「读不出层号」的块稳定排在最后（不参与任何算术）。
_NO_LAYER = 1 << 30


def block_modules(ctx: ProbeContext) -> List[Tuple[str, List[str]]]:
    """角色模块 ⇒ 块（层）。**通用规则**：角色模块的父模块就是块。

    返回 [(块名, 块内角色列表)]，按层号排序；取不到层号的排在最后（不猜层号）。
    """
    roles = ctx.roles()
    parents: Dict[str, set] = {}
    for r in ("attention-like", "ssm-like", "mlp-like"):
        for nm in roles.get(r, []) or []:
            p = str(nm).rsplit(".", 1)[0] if "." in str(nm) else str(nm)
            parents.setdefault(p, set()).add(r)
    out = [(p, sorted(v)) for p, v in parents.items()]
    # 层号取不到就排最后：**不写 `or 0`**（那会把「不知道层号」折叠成「第 0 层」，PY-6）
    out.sort(key=lambda kv: (_layer_index(kv[0]) is None,
                             _layer_index(kv[0]) if _layer_index(kv[0]) is not None
                             else _NO_LAYER, kv[0]))
    return out


def _sample_positions(pos_mask: Optional[torch.Tensor], T: int, dev: str,
                      min_pos: int, sub_pos: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """要读的位置（被评测位置优先，不够用整窗）与跨层比较用的子样本位置。"""
    import torch
    if pos_mask is not None and bool(pos_mask.any()):
        sel = torch.nonzero(pos_mask[0].bool(), as_tuple=False).squeeze(-1)
        frame = "evaluated"
    else:
        sel = torch.arange(T, device=dev)
        frame = "window"
    if int(sel.numel()) < min_pos:
        sel = torch.arange(T, device=dev)
        frame = "window"
    n_sel = int(sel.numel())
    n_take = min(sub_pos, n_sel)
    sub = sel[torch.linspace(0, n_sel - 1, n_take, device=dev).long()]
    return sel, sub, frame


# --------------------------------------------------------------------- 逐层表示几何
class InnerGeomProbe(Probe):
    key = "inner"
    needs_roles = ()
    unit = "scalar"

    def collect(self, ctx: ProbeContext) -> List:
        import numpy as np
        import torch
        b, model, dev = ctx.batch, ctx.model, ctx.device
        blocks = block_modules(ctx)
        if not blocks:
            return []
        mods = dict(model.named_modules())
        blocks = [(p, r) for p, r in blocks if p in mods]
        if not blocks:
            return []

        budget = b.extra.get("inner") or {}
        min_pos = int(budget.get("min_positions") or DEFAULT_MIN_POS)
        sub_pos = int(budget.get("sub_positions") or DEFAULT_SUB_POS)

        ids = b.input_ids.to(dev)
        T = int(ids.shape[1])
        sel, sub, frame = _sample_positions(b.positions, T, dev, min_pos, sub_pos)
        n_sel = int(sel.numel())

        in_rows: Dict[str, torch.Tensor] = {}
        out_rows: Dict[str, torch.Tensor] = {}

        def _mk_pre(name):
            def fn(mod, args, kwargs):
                x = kwargs.get("hidden_states")
                if x is None:
                    for a in args:
                        if torch.is_tensor(a):
                            x = a
                            break
                if torch.is_tensor(x) and int(x.dim()) == 3:
                    in_rows[name] = x[0].detach().index_select(0, sub).to("cpu").to(torch.float32)
            return fn

        def _mk_out(name):
            def fn(mod, args, out):
                o = out
                if isinstance(o, (tuple, list)):
                    o = o[0] if o else None
                if torch.is_tensor(o) and int(o.dim()) == 3:
                    out_rows[name] = o[0].detach().index_select(0, sub).to("cpu").to(torch.float32)
            return fn

        handles = []
        for name, _r in blocks:
            handles.append(mods[name].register_forward_pre_hook(_mk_pre(name), with_kwargs=True))
            handles.append(mods[name].register_forward_hook(_mk_out(name)))

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                model(input_ids=ids)
        finally:
            for h in handles:
                h.remove()
            model.train(was_training)

        names = [p for p, _r in blocks]
        n_feat = max(int(t.shape[-1]) for t in out_rows.values()) if out_rows else 0
        if not n_feat:
            return []

        # 词向量行：同一批位置上的 token 在 embedding 地址上的读数（不跑模型不算数）。
        emb_w = None
        for nm in ctx.module_names_of("embed-like"):
            m = mods.get(nm)
            w = getattr(m, "weight", None)
            if w is not None and int(w.dim()) == 2:
                emb_w = w.detach()
                break
        tok_ids = ids[0].index_select(0, sel).to("cpu").to(torch.int64)

        def _stack(store: Dict[str, torch.Tensor]) -> np.ndarray:
            n = int(sub.numel())
            out = np.full((len(names), n, n_feat), np.nan, dtype=np.float64)
            for i, nm in enumerate(names):
                t = store.get(nm)
                if t is None:
                    continue
                out[i, :t.shape[0], :t.shape[-1]] = t.numpy()
            return out

        representation, head_ir, needs = _ir_maps()
        cal = Caliber(estimator="atlas_runtime.probes.inner",
                      rowset=b.extra.get("rowset", "?"), n=n_sel,
                      aggregation="none", scope=b.extra.get("scope", "n/a"),
                      extra=dict(b.extra.get("cal_extra") or {},
                                 level="l1", position_frame=frame, n_positions=n_sel,
                                 n_blocks=len(names), sub_positions=int(sub.numel()),
                                 budget_source=("request" if budget.get("min_positions") is not None
                                                else "probe_default")))
        ctx.set_caliber(cal)

        block_axis = Axis("layer", names)
        pos_axis = Axis("position", [int(i) for i in sub.tolist()])
        feat_axis = Axis("feature", list(range(n_feat)))
        # 这条读数的 L2 推导在哪几份 IR 文档上：由 worker 按 `ir/ir_docs_by_probe.json`
        # 的**探针族名**附上（含内容摘要）。探针里不抄第二份文档清单（会漂移）。
        meta = {"ir_level": "l1", "ir_formulas": representation,
                "needs_formula": needs, "primary_axis": "layer",
                "ir_docs_from": "ir/ir_docs_by_probe.json#inner",
                "position_frame": frame,
                "n_positions": n_sel, "sub_positions": int(sub.numel())}

        in_arr, out_arr = _stack(in_rows), _stack(out_rows)
        pos_arr = sel.to("cpu").to(torch.int64).numpy()
        tok_arr = tok_ids.numpy()
        out: List = [
            self.make(ctx, "layer_in", in_arr, kind="matrix", unit="scalar",
                      caliber=with_value_dtype(cal, in_arr),
                      axes={"layer": block_axis, "position": pos_axis,
                            "feature": feat_axis},
                      meta=dict(meta, meaning="进入每个块的激活（抽样位置，原样读出）")),
            self.make(ctx, "layer_out", out_arr, kind="matrix", unit="scalar",
                      caliber=with_value_dtype(cal, out_arr),
                      axes={"layer": block_axis, "position": pos_axis,
                            "feature": feat_axis},
                      meta=dict(meta, meaning="离开每个块的激活（抽样位置，原样读出）")),
            self.make(ctx, "position_index", pos_arr,
                      kind="vector", unit="count", caliber=with_value_dtype(cal, pos_arr),
                      axes={"read_position": Axis("read_position", list(range(n_sel)))},
                      meta=dict(meta, meaning="这次读的是序列里的哪些位置（地址，不是算术）")),
            self.make(ctx, "input_tokens", tok_arr, kind="vector", unit="count",
                      caliber=with_value_dtype(cal, tok_arr),
                      axes={"position": Axis("position",
                                             [int(i) for i in sel.tolist()])},
                      meta=dict(meta, meaning="被读位置上的 token id（请求里的输入）")),
        ]
        if emb_w is not None:
            rows = emb_w.index_select(0, sel.to(emb_w.device)).to("cpu").to(torch.float32)
            row_arr = rows.numpy()
            out.append(self.make(ctx, "token_rows", row_arr, kind="matrix", unit="scalar",
                                 caliber=with_value_dtype(cal, row_arr),
                                 axes={"position": Axis("position",
                                                        [int(i) for i in sel.tolist()]),
                                       "feature": Axis("feature",
                                                       list(range(int(rows.shape[-1]))))},
                                 meta=dict(meta, meaning="这些 token 在 embedding 地址上的行")))
        return out


# --------------------------------------------------------------------- 逐头几何
class HeadGeomProbe(Probe):
    key = "head"
    needs_roles = ("attention-like",)
    unit = "scalar"

    def collect(self, ctx: ProbeContext) -> List:
        import numpy as np
        import torch
        b, model, dev = ctx.batch, ctx.model, ctx.device
        ids = b.input_ids.to(dev)
        mods = dict(model.named_modules())
        cfg = dict(ctx.manifest.get("config") or {})
        budget = b.extra.get("head") or {}
        max_q = int(budget.get("max_query_positions") or DEFAULT_MAX_Q)
        names = [nm for nm in ctx.module_names_of("attention-like") if nm in mods]
        if not names:
            return []

        specs, skipped = [], []
        for nm in names:
            sp = _derive_spec(mods[nm], cfg)
            if sp.get("ok"):
                sp["name"] = nm
                specs.append(sp)
            else:
                skipped.append((nm, sp.get("reason", "unknown")))
        if not specs:
            return []

        caps: Dict[Tuple[str, str], torch.Tensor] = {}
        ropes: Dict[str, torch.Tensor] = {}
        rotary_out: Dict[str, torch.Tensor] = {}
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

        for sp in specs:
            for key in ("q", "k", "v"):
                handles.append(sp["proj"][key].register_forward_hook(_mk_cap(sp["name"], key)))
            # qk_norm 是**模块**：挂上它的 forward hook ⇒ 读到的是模型自己归一化后的结果，
            # 不需要在 Python 里再执行一次该模块（那是替模型做算术）。
            for nkey in ("q_norm", "k_norm"):
                m = sp.get(nkey)
                if m is not None:
                    handles.append(m.register_forward_hook(_mk_cap(sp["name"], nkey)))
            handles.append(mods[sp["name"]].register_forward_pre_hook(_mk_rope_arg(sp["name"]),
                                                                     with_kwargs=True))

        def _mk_rotary(nm):
            def fn(mod, args, out):
                cs = _as_cos_sin(out)
                if cs is not None:
                    rotary_out[nm] = cs
            return fn

        for nm, m in model.named_modules():
            if _looks_rotary(m):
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
        # 查询位置：**与 attention 探针同帧**（位置 i 负责预测 token i+1 ⇒ 查询位取 i）
        tgt = b.target_ids.to(dev)
        ok = torch.zeros(T, dtype=torch.bool, device=dev)
        ok[: T - 1] = (tgt[0, 1:] >= 0)
        if b.positions is not None:
            ok[: T - 1] = ok[: T - 1] & b.positions.to(dev)[0, 1:].bool()
        qsel = torch.nonzero(ok, as_tuple=False).squeeze(-1)
        frame = "evaluated"
        if int(qsel.numel()) == 0:
            qsel = torch.arange(T, device=dev)
            frame = "window"
        if int(qsel.numel()) > max_q:
            step = max(1, int(qsel.numel()) // max_q)
            qsel = qsel[::step][:max_q]
        n_q = int(qsel.numel())
        if n_q == 0:
            return []

        _representation, head_ir, needs = _ir_maps()

        def _read(key: str, layer: str, positions: torch.Tensor) -> Optional[np.ndarray]:
            t = caps.get((layer, key))
            if t is None:
                return None
            return (t[0].detach().index_select(0, positions).to("cpu")
                    .to(torch.float32).numpy())

        used: List[str] = []
        q_rows: List[np.ndarray] = []
        k_rows: List[Optional[np.ndarray]] = []
        v_rows: List[Optional[np.ndarray]] = []
        spec_rows: List[List[float]] = []
        rope_sources: List[Dict[str, str]] = []
        rope_pair = None
        rope_pair_source = "absent"
        for sp in specs:
            if (sp["name"], "q") not in caps:
                continue
            q_read = _read("q", sp["name"], qsel)
            k_read = _read("k", sp["name"], torch.arange(T, device=dev))
            v_read = _read("v", sp["name"], torch.arange(T, device=dev))
            if q_read is None:
                continue
            # qk_norm 存在时读它自己的输出；读不到就不要拿没归一的数冒充。
            for tagged, nkey in (("q", "q_norm"), ("k", "k_norm")):
                if sp.get(nkey) is not None:
                    got = _read(nkey, sp["name"],
                                qsel if tagged == "q" else torch.arange(T, device=dev))
                    if got is None:
                        return []
                    if tagged == "q":
                        q_read = got
                    else:
                        k_read = got
            used.append(sp["name"])
            q_rows.append(q_read)
            k_rows.append(k_read)
            v_rows.append(v_read)
            pair = ropes.get(sp["name"])
            if pair is not None:
                rope_src = "position_embeddings"
            elif rotary_out:
                # 位置嵌入是**整个前向共享的一份**（模型只算一次）：可以用，但必须写明
                # 它来自哪个模块 —— 不能冒充「这一层自己读到的旋转输入」。
                shared_name, pair = list(rotary_out.items())[-1]
                rope_src = "rotary_module:%s" % shared_name
            else:
                rope_src = "absent"
            rope_sources.append({"layer": sp["name"], "rope_source": rope_src})
            if pair is not None and rope_pair is None:
                rope_pair = pair
                rope_pair_source = rope_src
            spec_rows.append([float(sp["heads"]), float(sp["kv_heads"]), float(sp["head_dim"]),
                              float(sp["scale"]), float(sp["gated_q"]), float(sp["qk_norm"])])

        if not used:
            return []

        def _pad_stack(arrs: Sequence[Optional[np.ndarray]]) -> np.ndarray:
            ok = [a for a in arrs if a is not None]
            n_feat = max(int(a.shape[-1]) for a in ok)
            out = np.full((len(arrs), int(arrs[0].shape[0]) if arrs[0] is not None else 0,
                           n_feat), np.nan, dtype=np.float64)
            for i, a in enumerate(arrs):
                if a is None:
                    continue
                out[i, :a.shape[0], :a.shape[1]] = a
            return out

        cal = Caliber(estimator="atlas_runtime.probes.head",
                      rowset=b.extra.get("rowset", "?"), n=n_q,
                      aggregation="none", scope=b.extra.get("scope", "n/a"),
                      extra=dict(b.extra.get("cal_extra") or {},
                                 level="l1", position_frame=frame, n_query_positions=n_q,
                                 n_attn_modules=len(used),
                                 skipped_modules=[s[0] for s in skipped],
                                 budget_source=("request" if budget.get("max_query_positions")
                                                is not None else "probe_default")))
        ctx.set_caliber(cal)

        layer_axis = Axis("layer", used)
        q_axis = Axis("query_position", [int(i) for i in qsel.tolist()])
        key_axis = Axis("key_position", list(range(T)))
        common = {"ir_level": "l1", "ir_formulas": head_ir, "needs_formula": needs,
                  "ir_docs_from": "ir/ir_docs_by_probe.json#inner",
                  "primary_axis": "layer", "rope_sources": rope_sources}
        q_arr, k_arr, v_arr = _pad_stack(q_rows), _pad_stack(k_rows), _pad_stack(v_rows)
        spec_arr = np.asarray(spec_rows, dtype=np.float64)
        qpos_arr = qsel.to("cpu").to(torch.int64).numpy()

        out: List = [
            self.make(ctx, "q", q_arr, kind="matrix", unit="scalar",
                      caliber=with_value_dtype(cal, q_arr),
                      axes={"layer": layer_axis, "query_position": q_axis,
                            "feature": Axis("feature",
                                            list(range(int(q_rows[0].shape[-1]))))},
                      meta=dict(common,
                                meaning="q 投影（或 qk_norm 之后）在被选查询位置上的读数")),
            self.make(ctx, "k", k_arr, kind="matrix", unit="scalar",
                      caliber=with_value_dtype(cal, k_arr),
                      axes={"layer": layer_axis, "key_position": key_axis,
                            "feature": Axis("feature", list(range(int(
                                k_rows[0].shape[-1] if k_rows[0] is not None else 0))))},
                      meta=dict(common,
                                meaning="k 投影在全序列位置上的读数（注意力分布的另一端）")),
            self.make(ctx, "v", v_arr, kind="matrix", unit="scalar",
                      caliber=with_value_dtype(cal, v_arr),
                      axes={"layer": layer_axis, "key_position": key_axis,
                            "feature": Axis("feature", list(range(int(
                                v_rows[0].shape[-1] if v_rows[0] is not None else 0))))},
                      meta=dict(common, meaning="v 投影在全序列位置上的读数")),
            self.make(ctx, "spec", spec_arr, kind="matrix",
                      unit="table", caliber=with_value_dtype(cal, spec_arr),
                      axes={"layer": layer_axis,
                            "field": Axis("field", ["heads", "kv_heads", "head_dim",
                                                   "scale", "gated_q", "qk_norm"])},
                      meta=dict(common,
                                note="头维 = 形状事实；缩放因子是注意力分布公式的口径输入"
                                     "（读不到时是 NaN 并记 scale_source，不猜）",
                                skipped_modules=[s[0] for s in skipped],
                                position_frame=frame)),
            self.make(ctx, "query_positions", qpos_arr,
                      kind="vector", unit="count", caliber=with_value_dtype(cal, qpos_arr),
                      axes={"query_position": q_axis},
                      meta=dict(common, primary_axis="query_position",
                                meaning="读到的是哪些查询位置（序列中的绝对位置）")),
        ]
        if rope_pair is not None:
            for i, tensor in enumerate(rope_pair):
                rope_arr = (tensor.detach().to("cpu").to(torch.float32)
                            .reshape(-1, int(tensor.shape[-1])).numpy())
                n_rope_pos = int(rope_arr.shape[0])
                if n_rope_pos != T:
                    # 位置轴对不上就**不交**这条读数：把 T 个轴标签贴到 T' 行数据上
                    # 是伪造身份（PY-6：不硬凑，说明为什么没这个量）。
                    out.append(self.make(ctx, "rope_position_mismatch",
                                         np.asarray([n_rope_pos], dtype=np.int64),
                                         kind="vector", unit="count",
                                         caliber=with_value_dtype(cal, np.asarray([n_rope_pos])),
                                         axes={"reading": Axis("reading", ["rope_positions"])},
                                         meta=dict(common, primary_axis="reading",
                                                   meaning="位置嵌入的行数 %d 与序列长 %d 不一致"
                                                          " ⇒ rope_cos / rope_sin 不产出"
                                                          % (n_rope_pos, T))))
                    break
                out.append(self.make(ctx, "rope_cos" if i == 0 else "rope_sin",
                                     rope_arr,
                                     kind="matrix", unit="scalar",
                                     caliber=with_value_dtype(cal, rope_arr),
                                     axes={"position": Axis("position", list(range(T))),
                                           "feature": Axis("feature",
                                                           list(range(int(tensor.shape[-1]))))},
                                     meta=dict(common, primary_axis="position",
                                               rope_source=rope_pair_source,
                                               needs_formula={"rotation_pre": needs["rotation_pre"]},
                                               meaning="模型自己算出的位置嵌入（旋转的输入）")))
        return out
