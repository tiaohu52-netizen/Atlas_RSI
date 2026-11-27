"""atlas_runtime.probes.space_geom -- **向量空间的几何**：只出 L1 读数

**为什么要有它**：结构（层/宽度/头数）和注意力都在空间里，但"词表长什么样、向量挤在
哪儿"这一面还得读模型自己的参数。本探针**只读模型自己的 embedding / unembedding
参数**（不跑前向），并且**只做读出**：把抽样到的词向量行、它们的 token id、以及
分词器给出的类型标签原样交出去。

设计 §3.2 PY-1：能量谱、各向异性、词对余弦、有效秩、逐类统计都是 L2 ——
它们只由这些读数算出，不访问模型 ⇒ 写成 IR 公式由 Rust 求值。
其中**特征值谱**（`effective_rank` / `top2_share` / `spectral_gap`）在 Rust 侧
还没有对应公式：这里交出的仍是**原始 Gram 输入所需的张量本身**（抽样行矩阵），
并把这几个量登记在 `needs_formula` 里 —— 既不在 Python 里暂时代算，
也不因为算不了就把问题删掉（ATLAS.md「能定义就必须保留定义」）。

**口径纪律**：全部**随机抽样**（词表大 ⇒ 不全量读），抽样规模与随机种子
由请求/批次给出（`batch.extra['space_geom']`）⇒ 是口径，不是代码里的常量。
没有 embedding（角色缺失）就**不出数**，不拿别的矩阵凑。
"""
from __future__ import annotations
from .. import data_tables

from typing import List


from .base import Probe, ProbeContext, with_value_dtype

#: token 类型标签的取值顺序 —— 由**分词器前端**给出（数据），探针不判定类型。
CLASSES = data_tables.ref("protocol_tables", "space_geom.classes", kind="tuple")

#: 抽样规模缺省值：**不是**数值护栏，只是「读多少行」的地址预算；请求可覆盖。
#: 用了缺省值必须**记进口径**（``sample_rows_source`` / ``sample_seed_source``）：
#: 「请求给的」和「探针自己挑的」是两件不同的事，下游要靠这个字段判能否复算（PY-6 / PY-9）。
DEFAULT_SAMPLE_ROWS = 256
DEFAULT_SAMPLE_SEED = 20261021


class SpaceGeomProbe(Probe):
    """词向量与输出词向量的**抽样读数**（几何算术在 IR 上）。"""

    key = "space"
    needs_roles = ("embed-like",)
    unit = "scalar"

    def collect(self, ctx: ProbeContext) -> List:
        import numpy as np
        import torch
        roles = ctx.roles()
        mods = dict(ctx.model.named_modules())

        def _weight(role: str):
            for nm in roles.get(role) or []:
                m = mods.get(nm)
                w = getattr(m, "weight", None)
                if w is not None and int(w.dim()) == 2:
                    return nm, w.detach()
            return None, None

        emb_name, emb = _weight("embed-like")
        if emb is None:
            return []                     # 没有词向量 ⇒ 不出数（不编）
        unemb_name, unemb = _weight("lm_head")

        cfg = ctx.batch.extra.get("space_geom") or {}
        n_rows_requested = cfg.get("sample_rows")
        n_sample = int(n_rows_requested or DEFAULT_SAMPLE_ROWS)
        seed_requested = cfg.get("seed")
        seed = int(seed_requested if seed_requested is not None else DEFAULT_SAMPLE_SEED)

        V, D = int(emb.shape[0]), int(emb.shape[1])
        g = torch.Generator(device="cpu").manual_seed(seed)
        population = V if unemb is None else min(V, unemb.shape[0])
        n_rows = min(n_sample, population)
        idx = torch.randperm(population, generator=g)[:n_rows]

        cal = ctx.caliber()
        cal = type(cal)(estimator="atlas_runtime.probes.space_geom",
                        rowset=cal.rowset, n=cal.n,
                        aggregation="none", scope=cal.scope,
                        extra=dict(cal.extra or {}, level="l1", vocab=V, dim=D,
                                   sample_rows=n_rows, sample_seed=seed, sample_population_rows=population,
                                   sample_rows_source=("request" if n_rows_requested is not None
                                                      else "probe_default"),
                                   sample_seed_source=("request" if seed_requested is not None
                                                       else "probe_default"),
                                   read_addresses=[emb_name, unemb_name or ""]))
        ctx.set_caliber(cal)

        # 这些 L2 量原来都在本文件里用 torch / numpy 算（pca_lowrank / eigvalsh /
        # 逐行余弦 / 均值范数比）；现在它们由 IR 公式产出，Python 只交读数。
        ir_l2 = {"pair_cos": "atlas.cos_matrix",
                 "embed_unembed_cos": "atlas.cos_matrix",
                 "class_centroid_cos": "atlas.cos_matrix",
                 "embed_anisotropy": "mean(embed, token) 的 norm 与逐行 norm 的均值之比",
                 "class_size": "逐类计数（分词器标签的直方图，公式 mean/count）"}
        ir_l2.update({
            "embed_energy": "atlas.gram 之后 atlas.principal_energy（主方向能量＝谱的最大值）",
            "unembed_energy": "同上，载荷换成 unembed",
            "embed_eff_rank": "atlas.gram 之后 atlas.spectral_participation_ratio（谱参与比）",
            "unembed_eff_rank": "同上，载荷换成 unembed",
            "class_eff_rank": "同上，载荷按类聚合",
        })
        # 内核（`eigvalsh`，Jacobi）补上后，这几条从「待补公式」变成了公式数据；
        # 与坐标能量有效份数（`coordinate_energy_effective_count`）是两个量，互不顶替。
        needs = {"embed_nn_dup": "要先取每行的最大非自身余弦：需要按轴下标排除对角，"
                                 "语言里还没有轴下标载荷（见 ir/probe_spectral_geometry.json 的 needs_formula）"}
        meta = {"ir_level": "l1", "ir_formulas": ir_l2, "needs_formula": needs,
                "primary_axis": "sample", "sample_seed": seed, "vocab": V, "dim": D,
                "sample_rows_source": ("request" if n_rows_requested is not None
                                       else "probe_default"),
                "sample_seed_source": ("request" if seed_requested is not None
                                       else "probe_default")}

        embed_arr = emb.index_select(0, idx.to(emb.device)).to("cpu").to(torch.float32).numpy()
        ids_arr = idx.to(torch.int64).numpy()
        out = [
            self.make(ctx, "embed_sample", embed_arr, kind="matrix", unit="scalar",
                      caliber=with_value_dtype(cal, embed_arr),
                      axes={"sample": _axis("sample", list(range(n_rows))),
                            "feature": _axis("feature", list(range(D)))},
                      meta=dict(meta, meaning="抽样到的输入词向量行（原样读出）")),
            self.make(ctx, "embed_sample_ids", ids_arr, kind="vector", unit="index",
                      caliber=with_value_dtype(cal, ids_arr),
                      axes={"sample": _axis("sample", list(range(n_rows)))},
                      meta=dict(meta, meaning="这些行是哪些 token id",
                                why_unit="token id 是地址键（index），不是计数")),
            self.make(ctx, "vocab_size", float(V), unit="count",
                      caliber=with_value_dtype(cal, float(V)),
                      meta=dict(meta, meaning="词表大小（形状事实）")),
            self.make(ctx, "embed_dim", float(D), unit="count",
                      caliber=with_value_dtype(cal, float(D)),
                      meta=dict(meta, meaning="词向量维数（形状事实）")),
        ]
        if unemb is not None:
            bound = emb.dtype == unemb.dtype and emb.is_set_to(unemb)
            unembed_arr = (unemb.index_select(0, idx.to(unemb.device)).to("cpu").to(torch.float32).numpy())
            out.append(self.make(ctx, "unembed_sample", unembed_arr, kind="matrix",
                                 unit="scalar", caliber=with_value_dtype(cal, unembed_arr),
                                 axes={"sample": _axis("sample", list(range(n_rows))),
                                       "feature": _axis("feature", list(range(unemb.shape[1])))},
                                 meta=dict(meta, meaning="输出词表同一批 id 的行（原样读出）",
                                           weight_tied=bound)))
        classes = ctx.cache.get("token_classes")
        if classes is not None:
            cls_arr = np.asarray(classes).reshape(-1).astype(np.int64)
            out.append(self.make(ctx, "class_labels", cls_arr, kind="vector", unit="index",
                                 caliber=with_value_dtype(cal, cls_arr),
                                 axes={"vocab": _axis("vocab", list(range(int(
                                     np.asarray(classes).size))))},
                                 meta=dict(meta, class_order=list(CLASSES),
                                           why_unit="类型标签是分组键（index），不是计数",
                                           meaning="分词器前端给出的 token 类型标签（数据，不是模型算的）")))
        return out


def _axis(name, labels):
    from ..contract import Axis
    return Axis(name, labels)
