"""atlas_runtime.probes.transport -- **角色化**搬运（copy）剖面的 **L1 读数**

回答的两个问题（**读数层**，算术在 IR 上）：
  ① **自搬运**：模块的输出与它的输入有多对齐 ⇒ 需要的是 **成对激活**，余弦由公式
     `cos_matrix` / 逐行余弦在 Rust 里算；
  ② **外部增量**：外挂槽加在模块输出上的增量相对原输出多大、朝哪边 ⇒ 需要的是
     **增量张量与原输出张量**，比值与余弦同样由 IR 求值。

设计 §3.2 PY-1：Python 只返回在 IR 地址上直接读到的张量。本探针原来在 Python 里
算的逐行余弦、岭回归、pred_cos / pred_r2 / slot_ratio / slot_cos 全部移出；
岭回归（线性最小二乘）**还没有对应公式**，于是记成 `needs_formula`，
既不在 Python 里暂时代算，也不把问题删掉（ATLAS.md「能定义就必须保留定义」）。

**只认角色**：模块清单来自 manifest['roles']，代码里没有家族专属模块名。
专家容器（moe-expert）不纳入：它的输入是路由后的子集，位置与序列不对齐。

产出 bundle（全部 L1）：
  transport.in_module        逐模块输入激活   [module, position, feature]
  transport.out_module       逐模块输出激活   [module, position, feature]
  transport.slot_delta       外部槽给的增量   [module, position, feature]（有才出）
  transport.position_index   被评测行号       [position]
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


from ..contract import Axis, Caliber
from .base import Probe, ProbeContext


class TransportProbe(Probe):
    key = "transport"
    needs_roles = ()
    unit = "scalar"

    def _cal(self, b, n: int, aggregation: str) -> Caliber:
        return Caliber(estimator="atlas_runtime.probes.transport",
                       rowset=b.extra.get("rowset", "?"), n=int(n),
                       aggregation=aggregation, scope=b.extra.get("scope", "n/a"),
                       extra={"level": "l1", "source_dtype": "float32"})

    @staticmethod
    def _slot_deltas(ctx: ProbeContext) -> Dict[str, torch.Tensor]:
        """外部槽**自己报的**增量张量（调用方算好的东西，探针只搬运不重算）。"""
        import torch
        raw = ctx.cache.get("slot_deltas")
        if not raw:
            return {}
        if isinstance(raw, dict) and isinstance(raw.get("by_module"), dict):
            raw = raw["by_module"]
        out = {}
        for k, v in (raw or {}).items():
            if torch.is_tensor(v):
                out[k] = v
        return out

    def collect(self, ctx: ProbeContext) -> List:
        import numpy as np
        import torch
        b, model, dev = ctx.batch, ctx.model, ctx.device
        ids = b.input_ids.to(dev)
        mods = dict(model.named_modules())
        roles = ctx.roles()
        names: List[str] = []
        for r in ("attention-like", "mlp-like"):
            for nm in roles.get(r, []):
                if nm not in names and nm in mods:
                    names.append(nm)
        if not names:
            return []

        ins: Dict[str, torch.Tensor] = {}
        outs: Dict[str, torch.Tensor] = {}
        handles = []

        def _mk_in(name):
            def fn(mod, args, kwargs):
                x = kwargs.get("hidden_states")
                if x is None:
                    for a in args:
                        if torch.is_tensor(a):
                            x = a
                            break
                if torch.is_tensor(x):
                    ins[name] = x.detach()
            return fn

        def _mk_out(name):
            def fn(mod, args, out):
                o = out
                if isinstance(o, (tuple, list)):
                    o = o[0] if o else None
                if torch.is_tensor(o):
                    outs[name] = o.detach()
            return fn

        for nm in names:
            m = mods[nm]
            handles.append(m.register_forward_pre_hook(_mk_in(nm), with_kwargs=True))
            handles.append(m.register_forward_hook(_mk_out(nm)))

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                model(input_ids=ids)
        finally:
            for h in handles:
                h.remove()
            model.train(was_training)

        # ---- 被评测的行（位置 i 负责预测 token i+1 —— 这是**地址选择**，不是算术）----
        tgt = b.target_ids.to(dev)
        B, T = int(ids.shape[0]), int(ids.shape[1])
        row_mask = torch.zeros((B, T), dtype=torch.bool, device=dev)
        for bi in range(B):
            ok = torch.zeros(T, dtype=torch.bool, device=dev)
            ok[: T - 1] = (tgt[bi, 1:] >= 0)
            if b.positions is not None:
                ok[: T - 1] = ok[: T - 1] & b.positions.to(dev)[bi, 1:].bool()
            row_mask[bi] = ok

        deltas = self._slot_deltas(ctx)
        measured, not_called = [], []
        rows_in: List[np.ndarray] = []
        rows_out: List[np.ndarray] = []
        rows_delta: List[np.ndarray] = []
        n_tok = 0
        for nm in names:
            if nm not in ins or nm not in outs:
                not_called.append(nm)
                continue
            x, y = ins[nm], outs[nm]
            if x.dim() == 2:
                x = x.unsqueeze(0)
            if y.dim() == 2:
                y = y.unsqueeze(0)
            if x.shape[:2] != y.shape[:2]:
                not_called.append(nm)
                continue
            xs, ys = [], []
            for bi in range(min(x.shape[0], B)):
                sel = row_mask[bi][: x.shape[1]]
                if bool(sel.any()):
                    xs.append(x[bi][sel])
                    ys.append(y[bi][sel])
            if not xs:
                not_called.append(nm)
                continue
            X = torch.cat(xs, 0).detach().to("cpu").to(torch.float32).numpy()
            Y = torch.cat(ys, 0).detach().to("cpu").to(torch.float32).numpy()
            rows_in.append(X)
            rows_out.append(Y)
            n_tok = max(n_tok, int(X.shape[0]))
            d = deltas.get(nm)
            if d is not None and d.dim() == 3 and d.shape[:2] == y.shape[:2]:
                ds = []
                for bi in range(min(d.shape[0], B)):
                    sel = row_mask[bi][: d.shape[1]]
                    if bool(sel.any()):
                        ds.append(d[bi][sel])
                if ds:
                    rows_delta.append(torch.cat(ds, 0).detach().to("cpu")
                                      .to(torch.float32).numpy())
                else:
                    rows_delta.append(None)
            else:
                rows_delta.append(None)
            measured.append(nm)

        if not measured:
            return []

        def stack(arrs: List[Optional[np.ndarray]]) -> np.ndarray:
            """把逐模块的 [行, 特征] 读到同一条 [module, position, feature] 读数里。

            补齐用 NaN（该模块这一行没有这个张量 = 没读到），不补 0（PY-6）。
            """
            m = max(int(a.shape[1]) for a in arrs if a is not None)
            n = max(int(a.shape[0]) for a in arrs if a is not None)
            out = np.full((len(arrs), n, m), np.nan, dtype=np.float64)
            for i, a in enumerate(arrs):
                if a is None:
                    continue
                out[i, :a.shape[0], :a.shape[1]] = a
            return out

        module_axis = Axis("module", measured)
        pos_axis = Axis("position", list(range(n_tok)))
        n_feat = max(int(a.shape[1]) for a in rows_in)
        feat_axis = Axis("feature", list(range(n_feat)))
        cal = self._cal(b, n_tok, "none")
        ir_l2 = {"self_cos": "atlas.cos_matrix（逐行自相似）+ 均值",
                 "slot_cos": "atlas.cos_matrix（增量 vs 原输出）",
                 "slot_ratio": "atlas.ratio（‖Δ‖ / ‖out‖，两端都是范数公式）"}
        needs = {"ridge_pred_cos": "线性可预测性要先解最小二乘；Rust 侧还没有该公式",
                 "ridge_pred_r2": "同上（SSE / SST 需要拟合解）",
                 "slot_delta_from_ab": "由槽的 (A, B, scale) 合成增量需要 matmul 公式"}
        meta = {"modules": measured, "not_called": not_called, "n_tokens": n_tok,
                "ir_level": "l1", "ir_formulas": ir_l2, "needs_formula": needs,
                "primary_axis": "module",
                "slot_deltas": sorted(deltas.keys())}

        out: List = [
            self.make(ctx, "in_module", stack(rows_in), kind="matrix", unit="scalar",
                      caliber=cal, axes={"module": module_axis, "position": pos_axis,
                                         "feature": feat_axis},
                      meta=dict(meta, meaning="逐模块输入激活（被评测行，原样读出）")),
            self.make(ctx, "out_module", stack(rows_out), kind="matrix", unit="scalar",
                      caliber=cal, axes={"module": module_axis, "position": pos_axis,
                                         "feature": feat_axis},
                      meta=dict(meta, meaning="逐模块输出激活（被评测行，原样读出）")),
            self.make(ctx, "position_index", np.arange(n_tok, dtype=np.int64),
                      kind="vector", unit="count", caliber=cal,
                      axes={"position": pos_axis},
                      meta=dict(meta, meaning="读到的行在原序列里的相对序号")),
        ]
        if any(a is not None for a in rows_delta):
            out.append(self.make(ctx, "slot_delta", stack([a for a in rows_delta
                                                           if a is not None]),
                                 kind="matrix", unit="scalar", caliber=cal,
                                 axes={"module": Axis("module",
                                                      [m for m, a in zip(measured, rows_delta)
                                                       if a is not None]),
                                       "position": pos_axis, "feature": feat_axis},
                                 meta=dict(meta, meaning="外部槽自报的增量张量")))
        return out
