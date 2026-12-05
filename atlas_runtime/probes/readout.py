"""atlas_runtime.probes.readout -- 读数探针（**只出 L1 读数**）

**架构无关**：只要求模型是 CausalLM（输出 logits）⇒ dense / MoE / 任何家族都能跑。

本探针在 IR 地址上做**读出**：跑一次真实前向，把输出头的 logits、请求里的目标
token、被评测位置掩码与段标签原样交出去。熵 / NLL / 命中率 / 分段均值都不在这里算
——设计 §3.2 PY-1：任何「不访问模型、仅由已有值算出」的量都是 L2，必须写成 IR
公式由 Rust 求值。本文件里出现的那些名字（entropy / nll / hit）只作为
**待求值的 IR 计算**登记在 bundle 的 meta 里，值不由 Python 产出。

产出 bundle（全部 L1）：
  readout.logits      输出头 logits（[position, vocab]，一次真实前向读到的张量，float32）
  readout.target      逐位置目标 token id（[position]，unit=index：nll 的签名要求 index）
  readout.eval_mask   被评测位置（[position]，unit=flag，0/1）
  readout.seg_ids     逐位置段 id（[position]，unit=index，有段轴时）

对齐事实（`logits[i]` 预测 `target[i+1]`）写在 meta 里，由 IR 文档用切片/索引消费；
Python 不提前移位，因为移位之后的「逐位置 NLL」就不是读数而是计算了。

口径：teacher-forced、确定性、无采样；行集与 n 由 Batch 提供。
"""
from __future__ import annotations

from typing import List


from ..contract import Axis, Caliber
from .base import Probe, ProbeContext, with_value_dtype

def _read_addresses() -> List[str]:
    """本探针读到的地址（写进口径，供 IR 文档与复核对齐）。

    在函数里构造：模块级的字符串元组会被读成一张算子表（PY-4），而它只是地址清单。
    """
    return ["lm_head.logits", "request.target_ids", "request.positions", "request.seg_ids"]


class ReadoutProbe(Probe):
    key = "readout"
    needs_roles = ()
    unit = "scalar"

    def collect(self, ctx: ProbeContext) -> List:
        import torch
        b = ctx.batch
        model = ctx.model
        dev = ctx.device
        ids = b.input_ids.to(dev)
        tgt = b.target_ids.to(dev)
        with torch.no_grad():
            out = model(input_ids=ids)
            if hasattr(out, "logits"):
                logits = out.logits
            else:
                # 没有输出头就没有 logits：last_hidden_state 不是 next-token 观测，
                # **不许**顶替（缺失不折叠）。
                from ..adapters.base import MissingInput, MissingEdge
                head = getattr(model, "get_output_embeddings", None)
                declared = head() if callable(head) else None
                if declared is None:
                    raise MissingInput(
                        "模型没有输出头（get_output_embeddings 返回 None）："
                        "读到的是 %s 而不是 logits ⇒ 不能做 next-token 观测"
                        % type(out).__name__,
                        edges=[MissingEdge("output-head", "readout",
                                           "没有 LM head ⇒ 不能做 next-token 观测")],
                        where="readout",
                        hint="这个模型是嵌入模型（没有 LM head）；next-token 观测对它不成立，"
                             "请用 embed-like 角色的读数面，或换一个带输出头的模型。")
                logits = out[0]
        # 只做**搬运**：搬到 CPU、定 dtype、按位置轴展开。不做任何归约、除法或对数。
        lg = logits.detach().to("cpu").to(torch.float32)
        tg = tgt.detach().to("cpu").to(torch.int64)
        pos = None
        if b.positions is not None:
            pos = b.positions.detach().to("cpu").to(torch.int64)
        seg = None
        if b.seg_ids is not None and b.seg_names:
            seg = b.seg_ids.detach().to("cpu").to(torch.int64)

        n_rows = int(lg.shape[0]) * int(lg.shape[1])
        n_pos = int(lg.shape[1])
        cal = Caliber(estimator="atlas_runtime.probes.readout", rowset=b.extra.get("rowset", "?"),
                      n=n_rows, aggregation="none",
                      scope=b.extra.get("scope", "n/a"),
                      extra={"level": "l1", "read_addresses": _read_addresses(),
                             "forward_dtype": "float32",
                             "position_frame": "all_positions"})
        position_axis = Axis("position", list(range(n_rows)))
        vocab_axis = Axis("vocab", list(range(int(lg.shape[-1]))))
        # 这些量**曾经**在本文件里用 torch 算出来；现在它们是 IR 计算，
        # 由 Rust 用分发的公式求值（公式名 → crates/atlas-formula/formulas/model_math.atlas，
        # 文档自带公式源的走该文档的 local_formulas（正式字段；旧 meta.formula_sources 仅兼容），两条路都在 ir/ 里点名）。
        # 单位按 **IR 契约**写：`readout.target` 是 index（`atlas.nll` 的签名要求
        # index[pos]，count 不能冒充 index），`readout.eval_mask` 是 flag（`atlas.mask`
        # 要求 flag[pos]）。单位是可比性身份的一部分，不是描述文字。
        ir_l2 = {"nll": "atlas.nll", "nll_mean": "atlas.nll_mean",
                 "entropy": "atlas.softmax_entropy",
                 "hit": "atlas.top1_share / atlas.top1_hit_row（ir/probe_readout_top1_hit.json）",
                 "seg_nll": "atlas.nll", "seg_hit": "atlas.top1_share",
                 # 分组不是新语言能力：与该段标签比较得到 flag 载荷，再走掩码均值 / 份额
                 "seg_mean_by_label": "atlas.segment_mean(x, label, segment)",
                 "seg_share": "atlas.segment_share(x, label, segment)"}
        # 逐段各要一个节点（`segment` 是运行时的值 ⇒ N 段就是 N 条实例，与 nll_row 同一做法）；
        # 「等所有段一次算完」要的是 map-over-axis，那是阶段 5，不是这里的公式缺口。
        needs_formula = {}
        meta = {"alignment": "logits[:, i] 预测 target[:, i+1]；移位由 IR 的切片做",
                "ir_level": "l1", "ir_formulas": ir_l2, "needs_formula": needs_formula,
                "primary_axis": "position"}

        logits_arr = lg.reshape(-1, int(lg.shape[-1])).numpy()
        target_arr = tg.reshape(-1).numpy()
        mask_arr = (pos.reshape(-1) if pos is not None
                    else torch.ones(tg.shape, dtype=torch.int64)).numpy()
        out_b = [
            self.make(ctx, "logits", logits_arr,
                      kind="matrix", unit="scalar", caliber=with_value_dtype(cal, logits_arr),
                      axes={"position": position_axis, "vocab": vocab_axis},
                      meta=dict(meta, batch_major_shape=[int(lg.shape[0]), n_pos,
                                                         int(lg.shape[-1])])),
            self.make(ctx, "target", target_arr, kind="vector", unit="index",
                      caliber=with_value_dtype(cal, target_arr), axes={"position": position_axis},
                      meta=dict(meta, why_unit="atlas.nll 的签名要求 index[pos]；count 不冒充 index")),
            self.make(ctx, "eval_mask", mask_arr,
                      kind="vector", unit="flag", caliber=with_value_dtype(cal, mask_arr),
                      axes={"position": position_axis},
                      meta=dict(meta, note="1 = 该位置参与评测；掩码之外的位置由 IR 丢弃",
                                why_unit="atlas.mask / mask_row 要求 flag 载荷")),
        ]
        if seg is not None:
            seg_arr = seg.reshape(-1).numpy()
            out_b.append(self.make(ctx, "seg_ids", seg_arr, kind="vector",
                                   unit="index", caliber=with_value_dtype(cal, seg_arr),
                                   axes={"position": position_axis},
                                   meta=dict(meta, segment_names=list(b.seg_names),
                                             why_unit="段标签是分组键（index），不是计数")))
        return out_b


class ConditionReadoutProbe(ReadoutProbe):
    """**多条件**读数探针：同一模型、同一批次、只改一个输入条件（消融）。

    条件由 `ctx.cache['conditions']` 给出：{'A_orig': {'input_ids': …, 'target_ids': …}, …}
    ⇒ 每个条件各出**自己的 L1 读数**（`abl.logits@<cond>` / `abl.target@<cond>` …）。
    比较型判据（虚胖度、ΔNLL）是 IR 上的减法，不在这里折叠 —— 同一 snapshot 内
    两条读数已经带齐口径，Rust 侧按身份相减。
    """
    key = "abl"

    def collect(self, ctx: ProbeContext) -> List:
        conds: dict = ctx.cache.get("conditions") or {}
        if not conds:
            return []
        out = []
        b = ctx.batch
        fields = ("input_ids", "target_ids", "seg_ids", "positions")
        original = {field: getattr(b, field) for field in fields}
        try:
            for name, cb in conds.items():
                b.input_ids, b.target_ids = cb["input_ids"], cb["target_ids"]
                b.seg_ids = cb.get("seg_ids", original["seg_ids"])
                b.positions = cb.get("positions", original["positions"])
                res = ReadoutProbe.collect(self, ctx)
                for r in res:
                    r.key = "%s.%s@%s" % (self.key, r.key.split(".")[-1], name)
                    r.meta["condition"] = name
                out.extend(res)
        finally:
            for field, value in original.items():
                setattr(b, field, value)
        return out
