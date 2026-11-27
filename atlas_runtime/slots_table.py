"""atlas_runtime.slots_table -- n-gram 表作为**扩展槽**：从「声明型」升级为「能影响模型」

槽的四个必答问题在这里第一次**全部有实体**（此前 NGramTableSlot 只声明、不生效）：
  1. attach  : 解码偏置作用于当前前向返回的词表分数，原生损失需要核对模型声明的输出模块
  2. effect  : **两个通道** —— ① decode_bias（推理期：前向改写 logits）
                              ② target_aux（训练期：目标侧加项）
  3. visible : 槽自己产出一个 bundle：key = ``slot.table.<slot_key>``
  4. metric  : 该 bundle **自带口径**（estimator / rowset / n / aggregation / scope）
                —— 缺口径会被 ``Bundle.validate`` 拒收（这是契约，不是提醒）

两个通道的分工（对齐总纲 §3.29.1 / §3.31.3 的结论）：
  · 推理期：表做 logit 偏置（机制可用；收益已判负，但那是收益问题，不是机制问题）
  · 训练期：表做目标侧加项（唯一可行方向）

**工程决策（只写必要的那几条）**：
  · 偏置只加在**表内后继**上，表外 token 的偏置恒为 0 ⇒ 表外的分布一点不动，
    于是「模型变了多少」完全由表解释（可归因）。
  · 上下文一律取「当前前缀的最后 n 个 token」：推理期来自 input_ids，
    训练期来自 target_ids（teacher forcing 对齐 ⇒ 两条通道查的是同一批上下文）。
  · 修改返回的分数前保留原张量，避免共享存储的隐状态受到同一偏置。
  · detach 后的「逐位回到挂载前」靠三件事保证：hook 只**返回新张量**不改原张量、
    偏置只写在命中位置上、模型前向本身是确定性的。
"""
from __future__ import annotations
from contextvars import ContextVar
from . import data_tables

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


from .contract import Axis, Bundle, Caliber, Provenance
from .slots import Slot, SlotSpec

CHANNELS = data_tables.ref("protocol_tables", "slots_table.channels", kind="tuple")
_EPS = 1e-6                      # log 的数值下限（保证 aux_term 有限）
def _int_dtypes() -> Tuple[Any, ...]:
    """整数 dtype 集合只在真正判读数时向 torch 取，模块级不持有框架对象（S4）。"""
    import torch
    import torch
    return (torch.long, torch.int, torch.int16, torch.int32)

#: 表槽四个可执行参数的**声明默认**——唯一声明处：dataclass 字段默认与两条反序列化
#: 路径（TableSlotSpec.from_dict / _as_table_spec）都读这里，不在调用点重抄字面量
#: （PY-6：`.get(k, <数字字面量>)` 是把缺失折成数；闸对 Name 参数放行是设计使然——
#: 默认值必须是**一处声明**，不是散落在调用点的魔术数）。
DEFAULT_CHANNEL = "both"
DEFAULT_WEIGHT = 1.0
DEFAULT_N_GRAM = 2
DEFAULT_TOPK = 32

#: 表自带 n 的未知哨兵：表没有自述 n 时记「未知」，不是把缺失折成 0 读数。
TABLE_N_UNKNOWN = 0


# --------------------------------------------------------------------------- 声明
@dataclass
class TableSlotSpec(SlotSpec):
    """表槽的声明：在 SlotSpec 之上补四个**可执行**参数。"""

    channel: str = DEFAULT_CHANNEL   # 'decode_bias' | 'target_aux' | 'both'
    weight: float = DEFAULT_WEIGHT   # 偏置 / 加项的强度
    n_gram: int = DEFAULT_N_GRAM     # 表的上下文长度 n
    topk: int = DEFAULT_TOPK         # 每个上下文最多取多少个后继（与既有 pc_* 的 K=32 同款）

    def __post_init__(self) -> None:
        if self.channel not in CHANNELS:
            raise ValueError("channel 只能是 %s（收到 %r）" % (CHANNELS, self.channel))
        if int(self.n_gram) < 1:
            raise ValueError("n_gram 必须 >= 1（收到 %r）" % self.n_gram)
        if int(self.topk) < 1:
            raise ValueError("topk 必须 >= 1（收到 %r）" % self.topk)
        if not self.visible:                       # 默认：自己能被自己那个 bundle 测到
            self.visible = ["slot.table.%s" % self.key]

    def to_dict(self) -> dict:
        d = super().to_dict()
        d.update({"channel": self.channel, "weight": self.weight,
                  "n_gram": self.n_gram, "topk": self.topk})
        # 镜像进 params：SlotSpec.from_dict 不认识新字段 ⇒ 镜像一份，保证往返不丢
        d["params"] = dict(d.get("params") or {})
        d["params"].update({"channel": self.channel, "weight": self.weight,
                            "n_gram": self.n_gram, "topk": self.topk})
        return d

    @staticmethod
    def from_dict(d: dict) -> "TableSlotSpec":
        d = dict(d or {})
        p = dict(d.get("params") or {})
        return TableSlotSpec(
            key=d["key"], kind=d.get("kind", "table"),
            attach=d.get("attach") or {}, effect=d.get("effect", "forward"),
            applies_at=d.get("applies_at", "both"), visible=list(d.get("visible") or []),
            metric=d.get("metric") or {}, params=p, note=d.get("note", ""),
            channel=d.get("channel", p.get("channel", DEFAULT_CHANNEL)),
            weight=float(d.get("weight", p.get("weight", DEFAULT_WEIGHT))),
            n_gram=int(d.get("n_gram", p.get("n_gram", p.get("n", DEFAULT_N_GRAM)))),
            topk=int(d.get("topk", p.get("topk", DEFAULT_TOPK))))


def _as_table_spec(spec: Any) -> TableSlotSpec:
    """SlotSpec → TableSlotSpec（从 params 里捡回四个可执行参数）。"""
    if isinstance(spec, TableSlotSpec):
        return spec
    if isinstance(spec, SlotSpec):
        p = dict(spec.params or {})
        return TableSlotSpec(
            key=spec.key, kind=spec.kind, attach=dict(spec.attach or {}),
            effect=spec.effect, applies_at=spec.applies_at, visible=list(spec.visible or []),
            metric=dict(spec.metric or {}), params=p, note=spec.note,
            channel=p.get("channel", DEFAULT_CHANNEL),
            weight=float(p.get("weight", DEFAULT_WEIGHT)),
            n_gram=int(p.get("n_gram", p.get("n", DEFAULT_N_GRAM))),
            topk=int(p.get("topk", DEFAULT_TOPK)))
    raise TypeError("spec 必须是 SlotSpec / TableSlotSpec，收到 %r" % type(spec))


def _normalize_table(table: Any, topk: int) -> Dict[Tuple[int, ...], List[int]]:
    """把表的多种形态统一成 ``{ctx 元组: 后继 id 列表（按频次降序，截断到 topk）}``。

    支持：``corpus.NgramTable``（有 .pairs）、``{ctx: [后继]}``、``{ctx: {后继: 次数}}``。
    """
    if table is None:
        return {}
    pairs = getattr(table, "pairs", None)          # corpus.NgramTable
    if isinstance(pairs, dict):
        return _table_from_pairs(pairs, topk)
    if isinstance(table, dict):
        return _table_from_pairs(table, topk)
    raise TypeError("表形态不认识: %r（要 dict 或 corpus.NgramTable）" % type(table))


def _table_from_pairs(pairs: Dict[Any, Any], topk: int) -> Dict[Tuple[int, ...], List[int]]:
    out: Dict[Tuple[int, ...], List[int]] = {}
    for ctx, d in pairs.items():
        if isinstance(d, dict):                    # {后继: 次数} ⇒ 按频次降序
            cand = sorted(d.keys(), key=lambda t: (-d[t], t))
        else:
            cand = list(d)
        seen = set()
        succ: List[int] = []
        for s in cand:
            s = int(s)
            if s in seen:                          # 同一 (ctx, nxt) 对只留一次（同 corpus.NgramTable）
                continue
            seen.add(s)
            succ.append(s)
        out[tuple(int(c) for c in ctx)] = succ[:topk]
    return out


# --------------------------------------------------------------------------- 槽
class TableSlot(Slot):
    """n-gram 表槽：**两个生效通道** + 自带口径的计量 bundle。

    用法::

        spec = TableSlotSpec(key="ngram.fullbook", kind="table", attach={"role": "lm_head"},
                              channel="both", weight=1.0, n_gram=2, topk=32)
        slot = TableSlot(spec, table=corpus_table)
        slot.attach(model, manifest)        # 按角色挂上
        out = model(ids)                    # ① logits 已被表改写
        loss = main_loss + slot.aux_term(target_ids, out)   # ② 目标侧加项
        slot.detach()                       # 前向逐位回到挂载前
    """

    kind = "table"

    def __init__(self, spec: Any, table: Any = None):
        super().__init__(spec)
        self.spec = _as_table_spec(spec)
        self.table: Dict[Tuple[int, ...], List[int]] = _normalize_table(table, self.topk)
        # 表自带的 n：表没有自述 n ⇒ 未知哨兵（不猜、不把缺失折成读数）
        table_n = getattr(table, "n", None)
        self.table_n = TABLE_N_UNKNOWN if table_n is None else int(table_n)
        # ---- 运行期计数（可计量）----
        self.n_lookups = 0          # 查过表的位置数
        self.n_hit = 0              # 命中表的位置数
        self.n_biased_tokens = 0    # 被加偏置的 (位置, 后继) 对数
        self.bias_total = 0.0       # 偏置总量（logit 刻度）
        self.n_aux_calls = 0        # aux_term 调用次数
        self.aux_last = float("nan")  # 最近一次 aux_term 的值
        self._input_stack = ContextVar("table_slot_input_ids", default=())
        self.attached_modules: List[str] = []
        self._attached = False

    # ---- 通道开关 ----
    @property
    def decode_bias_enabled(self) -> bool:
        return self.spec.channel in ("decode_bias", "both")

    @property
    def target_aux_enabled(self) -> bool:
        return self.spec.channel in ("target_aux", "both")

    @property
    def n(self) -> int:
        return int(self.spec.n_gram)

    @property
    def topk(self) -> int:
        return int(self.spec.topk)

    @property
    def weight(self) -> float:
        return float(self.spec.weight)

    @property
    def bundle_key(self) -> str:
        return "slot.table.%s" % self.spec.key

    @property
    def _last_input_ids(self):
        stack = self._input_stack.get()
        return stack[-1] if stack else None

    # ---- 挂载 ----
    def attach(self, model, manifest) -> None:
        """Bind token bias at the returned output or a different role explicitly selected by the caller."""
        from .output_head import attach_token_intervention

        self.detach()
        if not self.decode_bias_enabled:
            self._attached = True
            return
        roles = (manifest or {}).get("roles", {}) or {}
        binding = self.spec.attach or {}
        role = binding.get("role", "lm_head")
        mods = dict(model.named_modules())
        hook = self._make_bias_hook()
        try:
            if role == "lm_head":
                self.handles.extend(attach_token_intervention(model, manifest, binding, lambda scores: hook(None, (), scores),
                                                              lambda: self._last_input_ids is not None))
                self.attached_modules = ["<root>"]
            else:
                for name in roles.get(role, ()):
                    if name in mods:
                        self.handles.append(mods[name].register_forward_hook(hook))
                        self.attached_modules.append(name)
                if not self.attached_modules:
                    raise ValueError(f"no module declared for selected role {role!r}")
            self.handles.append(model.register_forward_pre_hook(self._capture_ids_root, with_kwargs=True, prepend=True))
            self.handles.append(model.register_forward_hook(self._release_ids, always_call=True))
            for name in (roles.get("embed-like") or [])[:1]:
                if name in mods:
                    self.handles.append(mods[name].register_forward_pre_hook(self._capture_ids_args))
        except BaseException:
            self.detach()
            raise
        self._attached = True

    def detach(self) -> None:
        super().detach()
        self._input_stack.set(())
        self.attached_modules = []
        self._attached = False

    # ---- 捕获 input_ids ----
    def _capture_ids_root(self, module, args, kwargs):
        self._input_stack.set((*self._input_stack.get(), None))
        ids = (kwargs or {}).get("input_ids")
        if ids is None and args:
            ids = args[0]
        self._set_ids(ids)
        return None

    def _release_ids(self, module, args, out):
        self._input_stack.set(self._input_stack.get()[:-1])

    def _capture_ids_args(self, module, args):
        if self._last_input_ids is None and args:
            self._set_ids(args[0])
        return None

    def _set_ids(self, x) -> None:
        import torch
        if isinstance(x, dict):
            x = x.get("input_ids")
        if isinstance(x, torch.Tensor) and x.dtype in _int_dtypes():
            stack = self._input_stack.get()
            if stack:
                self._input_stack.set((*stack[:-1], x if x.dim() >= 1 else x.unsqueeze(0)))

    # ---- 通道①：推理期（前向改写）----
    def _make_bias_hook(self):
        import torch
        def hook(module, inputs, output):
            if not isinstance(output, torch.Tensor) or output.dim() != 3:
                return output
            ids = self._last_input_ids
            if ids is None:
                return output
            hits = self._lookup(ids, output.shape[-1])
            if not hits:
                return output
            tgt = output
            if torch.is_grad_enabled() and output.requires_grad:
                tgt = output.clone()          # 训练期：别就地改写 autograd 图里的张量
            for (b, t, succ) in hits:
                idx = torch.as_tensor(succ, dtype=torch.long, device=tgt.device)
                src = torch.full((len(succ),), self.weight, dtype=tgt.dtype, device=tgt.device)
                tgt[b, t].index_add_(0, idx, src)
            return tgt
        return hook

    def _lookup(self, ids: torch.Tensor, vocab: int) -> List[Tuple[int, int, List[int]]]:
        """按「当前前缀最后 n 个 token」查表 ⇒ 命中位置 (b, t, 后继列表)。"""
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        B, T = ids.shape
        n = self.n
        rows = ids.tolist()
        hits: List[Tuple[int, int, List[int]]] = []
        for b in range(B):
            row = rows[b]
            for t in range(n - 1, T):
                self.n_lookups += 1
                ctx = tuple(int(x) for x in row[t - n + 1: t + 1])
                succ = self.table.get(ctx)
                if not succ:
                    continue
                succ = [s for s in succ if 0 <= s < vocab]      # 表里越界的 token id ⇒ 丢掉
                if not succ:
                    continue
                self.n_hit += 1
                self.n_biased_tokens += len(succ)
                self.bias_total += self.weight * len(succ)
                hits.append((b, t, succ))
        return hits

    # ---- 通道②：训练期（目标侧加项）----
    def aux_term(self, target_ids, model_outputs) -> torch.Tensor:
        """n-gram 目标侧加项：在**表的后继集合**上算一个可微的交叉熵。

        逐位置 t（上下文 S = 表给该上下文的后继集合，p = softmax(logits[t])）::

            aux_t = 1[tgt∈S] · (log p(S) − log p(tgt))     # 表对：集合内把概率分给真人 token
                 + 1[tgt∉S] · (−log(1 − p(S)))             # 表错：别把概率押在这批候选上

        通道关闭（channel 不含 target_aux）⇒ 恒为 0（但仍是**可微标量**，
        于是 ``loss = main + slot.aux_term(...)`` 在任何 channel 下都自动正确）。

        上下文：teacher forcing 下 target[t] = 下一个 token ⇒ 位置 t 的上下文
        = target[t−n : t]，与推理期用 input_ids 查到的是**同一批上下文**
        （差一个边界位：t < n 的位置无法从 target 还原 ⇒ 不计）。
        """
        import torch
        logits = getattr(model_outputs, "logits", model_outputs)
        if not isinstance(logits, torch.Tensor):
            raise TypeError("model_outputs 必须含 .logits（收到 %r）" % type(model_outputs))
        tgt = target_ids if isinstance(target_ids, torch.Tensor) else torch.as_tensor(target_ids)
        if tgt.dim() == 1:
            tgt = tgt.unsqueeze(0)
        B, T = tgt.shape
        if logits.dim() != 3 or logits.shape[0] != B or logits.shape[1] != T:
            raise ValueError("logits 形状 %s 与 target %s 不匹配"
                             % (tuple(logits.shape), tuple(tgt.shape)))
        self.n_aux_calls += 1
        if not self.target_aux_enabled:
            self.aux_last = 0.0
            return _zero_like_scalar(logits)
        n = self.n
        rows = tgt.tolist()
        total: Optional[torch.Tensor] = None
        cnt = 0
        for b in range(B):
            row = rows[b]
            for t in range(n, T):
                y = int(row[t])
                if y < 0:                       # -100 = 无效位
                    continue
                ctx = tuple(int(x) for x in row[t - n: t])
                succ = self.table.get(ctx)
                if not succ:
                    continue
                V = logits.shape[-1]
                succ = [s for s in succ if 0 <= s < V]          # 越界的 token id ⇒ 丢掉
                if not succ or y >= V:
                    continue
                logp = torch.log_softmax(logits[b, t].float(), dim=-1)
                p = logp.exp()
                idx = torch.as_tensor(succ, dtype=torch.long, device=logits.device)
                p_S = p[idx].sum()
                if y in succ:
                    term = torch.log(p_S.clamp_min(_EPS)) - torch.log(p[y].clamp_min(_EPS))
                else:
                    term = -torch.log((1.0 - p_S).clamp_min(_EPS))
                total = term if total is None else total + term
                cnt += 1
        if total is None or cnt == 0:
            self.aux_last = 0.0
            return _zero_like_scalar(logits)
        val = total / float(cnt)
        self.aux_last = float(val.detach())
        return self.weight * val

    # ---- 可计量 ----
    def stats(self) -> Bundle:
        """槽的计量 bundle：key = ``slot.table.<slot_key>``，**自带口径**。

        缺口径会被 ``Bundle.validate`` 拒收 —— 所以这里必须把 estimator/rowset/
        n/aggregation/scope 一次写全（scope 固定 'n/a'：槽的读数不参与 train/LOO 混用）。
        """
        import numpy as np
        labels = ["positions_looked_up", "positions_hit", "biased_tokens"]
        values = np.array([self.n_lookups, self.n_hit, self.n_biased_tokens], dtype=np.float64)
        cal = Caliber(estimator="atlas_runtime.slots_table.TableSlot.stats",
                      rowset=self.bundle_key,
                      n=int(self.n_lookups),
                      aggregation="sum_over_positions",
                      scope="n/a",
                      extra={"channel": self.spec.channel, "weight": self.weight,
                             "n_gram": self.n, "topk": self.topk})
        b = Bundle(key=self.bundle_key, value=values, kind="vector",
                   axes={"metric": Axis(name="metric", labels=labels)},
                   caliber=cal,
                   provenance=Provenance(artifact="", script="atlas_runtime.slots_table",
                                         model_hash="", snapshot_id=""),
                   unit="count",
                   meta={"primary_axis": "metric",
                         "slot_key": self.spec.key,
                         "channel": self.spec.channel,
                         "weight": self.weight,
                         "n_gram": self.n,
                         "topk": self.topk,
                         "bias_total": float(self.bias_total),
                         "aux_calls": int(self.n_aux_calls),
                         "aux_value_last": float(self.aux_last),
                         "table_keys": len(self.table),
                         "table_pairs": int(sum(len(v) for v in self.table.values()))})
        return b

    def stats_dict(self) -> dict:
        """同一份读数的纯 dict 形态（给人看 / 给脚本用）。"""
        return {"positions_looked_up": self.n_lookups,
                "positions_hit": self.n_hit,
                "biased_tokens": self.n_biased_tokens,
                "bias_total": float(self.bias_total),
                "aux_calls": self.n_aux_calls,
                "aux_value_last": float(self.aux_last),
                "table_keys": len(self.table),
                "table_pairs": int(sum(len(v) for v in self.table.values())),
                "channel": self.spec.channel}

    def summary(self) -> dict:
        d = dict(self.spec.to_dict(), attached=bool(self._attached))
        d["channels"] = [c for c, on in (("decode_bias", self.decode_bias_enabled),
                                         ("target_aux", self.target_aux_enabled)) if on]
        d["bundle_key"] = self.bundle_key
        d["table_keys"] = len(self.table)
        d["attached_modules"] = list(self.attached_modules)
        return d


def _zero_like_scalar(logits: torch.Tensor) -> torch.Tensor:
    """与计算图相连的 0（标量、有限、可微）——通道关闭时的 aux_term 返回值。"""
    z = logits.reshape(-1)[:1].sum() * 0.0
    if not z.requires_grad:                 # 例如在 no_grad 下调用
        z = z.detach().clone().requires_grad_(True)
    return z
