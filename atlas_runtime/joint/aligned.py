#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""字符对齐的双塔测量对象：两塔 tokenizer 不同时的联合骨架前向。

Bonsai2（248320 词表、64 层、5120 hidden）与 Qwen3.5-0.8B（24 层、1024 hidden）
不是同一套 token ID，因此不能按 token 下标直接配对。这里把两份 token 流按
**字符区间**对齐：Qwen 位置 ``i`` 只配 Bonsai2 中“字符结束不晚于它”的最后一个
token ``j``，于是 ``b_j`` 只含 ``0..j`` 的信息，``j`` 的字符终点不晚于 ``i`` 的
终点 ⇒ 同位置线性映射仍然因果合法。

测量的骨架与已归档的历史实验脚本 `measure_coupling.py` 相同（``zero_bridge``：桥不参与计算，
两塔各跑各的前向，小塔 logits 是唯一 loss 来源），但两塔各用自己的 token 流：

* ``b_t``  大塔第 t 层输入 hidden，取在 ``bmap`` 位置；
* ``h_l``  小塔第 l 层输入 hidden，取在 ``qmap`` 位置；
* ``d_l``  ``-grad_{h_l} CE``，逐 token；
* ``p_l``  A/B 状态差的方向：语料分支 A 用真人 token，自轨迹分支 B 用小塔一步
  argmax 解码出的文本重新 tokenize 后对齐。

A/B 两分支的位置数可以不同，记录里分别给 ``n_a`` / ``n_b``；统计量按各分支自己的
位置数归一后再各半混合，即两分支合计口径。
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple


from .. import adapters, ir_eval, paths
from ..adapters.ternary_gguf import mount_lora
from .model import path_of

#: 软目标回调：``(ids_row, positions) -> (idx, prob)``，idx/prob 是 (N, k)。
#: 写成前向引用字符串：类型别名在模块级会求值，字符串形态不会把 numpy 拉进导入期（S4）。
SoftFn = "Callable[[Sequence[int], Sequence[int]], Tuple[np.ndarray, np.ndarray]]"


def _tok_offsets(tok, text: str, limit: int) -> Tuple[List[int], List[Tuple[int, int]]]:
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])[:limit]
    offs = [(int(a), int(b)) for a, b in enc["offset_mapping"][:limit]]
    return ids, offs


def _causal_map(
    q_offs: Sequence[Tuple[int, int]], b_offs: Sequence[Tuple[int, int]]
) -> Tuple[List[int], List[int]]:
    """Qwen 位置 → Bonsai2 的最后一个“结束不晚于它”的 token。"""
    ends = [e for _, e in b_offs]
    qs: List[int] = []
    bs: List[int] = []
    for qi, (_, qe) in enumerate(q_offs):
        k = bisect.bisect_right(ends, qe) - 1
        if k < 0:
            continue
        qs.append(qi)
        bs.append(k)
    return qs, bs


class _Capture:
    """捕获层**输入** hidden。"""

    def __init__(self, layers: Sequence[torch.nn.Module]) -> None:
        self.slots: List[Optional[torch.Tensor]] = [None] * len(layers)
        self.handles = []
        for index, layer in enumerate(layers):
            def hook(module, args, kwargs, index=index):
                del module
                h = kwargs.get("hidden_states")
                if h is None and args:
                    h = args[0]
                self.slots[index] = h

            self.handles.append(layer.register_forward_pre_hook(hook, with_kwargs=True))

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


@dataclass
class Injection:
    """一个交换点的可执行算子；坐标全是测量侧降维基。

    ``d_proj = ((b - mu_b) @ Phi^T) @ W``，再 ``delta = d_proj @ Psi``。
    """

    small_layer: int
    big_tap: int
    w: np.ndarray      # (dim_b, dim_g)
    phi: np.ndarray    # (dim_b, d_big)
    mu_b: np.ndarray   # (d_big,)
    psi: np.ndarray    # (dim_g, d_small)


@dataclass
class Encoding:
    """一条文本在两套 tokenizer 下的对齐结果。"""

    text: str
    ids_b: List[int]
    ids_s: List[int]
    qmap: List[int]
    bmap: List[int]
    common_end: int
    exact: int

    @property
    def pairs(self) -> int:
        return len(self.qmap)


@dataclass
class AlignedTower:
    """Bonsai2 × Qwen 的双塔测量对象（两塔冻结，只有小塔激活在计算图里）。"""

    big_spec: str
    small_spec: str
    device: str = "cuda"
    step: int = 0
    big: torch.nn.Module = field(init=False)
    small: torch.nn.Module = field(init=False)
    tok_b: object = field(init=False)
    tok_s: object = field(init=False)
    lora: object = field(init=False, default=None)
    stats: Dict[str, int] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.big, _meta = adapters.load_model(self.big_spec, device=self.device)
        self.big.eval()
        if self.step > 0:
            self.lora = mount_lora(self.big, self.step, self.device)
        self.small = AutoModelForCausalLM.from_pretrained(
            path_of(self.small_spec), dtype=torch.bfloat16
        ).to(self.device)
        self.small.eval()
        for param in self.big.parameters():
            param.requires_grad_(False)
        for param in self.small.parameters():
            param.requires_grad_(False)
        self.tok_b = AutoTokenizer.from_pretrained(
            str(paths.tokenizer_dir()), trust_remote_code=True
        )
        self.tok_s = AutoTokenizer.from_pretrained(
            path_of(self.small_spec), trust_remote_code=True
        )
        self.n_big = len(self.big.model.layers)
        self.n_small = len(self.small.model.layers)
        self.d_big = int(self.big.model.config.hidden_size)
        self.d_small = int(self.small.model.config.hidden_size)
        self.stats = {
            "chapters": 0, "q_tokens": 0, "b_tokens": 0, "aligned": 0,
            "exact_id_same": 0, "b_aligned": 0, "b_exact_id_same": 0,
        }

    # ---- 编码与对齐 ----
    def encode(self, text: str, limit: int) -> Encoding:
        ids_b, off_b = _tok_offsets(self.tok_b, text, limit)
        ids_s, off_s = _tok_offsets(self.tok_s, text, limit)
        if len(ids_b) < 2 or len(ids_s) < 2:
            return Encoding(text, ids_b, ids_s, [], [], 0, 0)
        common_end = min(off_b[-1][1], off_s[-1][1])
        qmap, bmap = _causal_map(off_s, off_b)
        # 只保留：字符终点不越过共同覆盖、且小塔还有下一个 token 可供预测的位置。
        keep_q, keep_b = [], []
        for qi, bi in zip(qmap, bmap):
            if off_s[qi][1] > common_end or qi >= len(ids_s) - 1:
                continue
            keep_q.append(qi)
            keep_b.append(bi)
        exact = sum(ids_s[a] == ids_b[b] for a, b in zip(keep_q, keep_b))
        return Encoding(text, ids_b, ids_s, keep_q, keep_b, common_end, exact)

    def _big_hidden(self, ids: Sequence[int], taps: Sequence[int]) -> List[torch.Tensor]:
        import torch
        capture = _Capture([self.big.model.layers[t] for t in taps])
        tensor = torch.tensor(list(ids), device=self.device, dtype=torch.long)[None]
        try:
            with torch.no_grad():
                self.big.model(input_ids=tensor, use_cache=False)
        finally:
            capture.remove()
        if any(h is None for h in capture.slots):
            raise RuntimeError("大塔有 tap 没有捕获到输入 hidden")
        return [h.detach() for h in capture.slots]

    def _small_grads(
        self,
        enc: Encoding,
        layers: Sequence[int],
        soft_fn: SoftFn,
        graph: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """小塔前向 + 逐 token 的 target/response 下降方向。"""
        import numpy as np
        import torch
        capture = _Capture([self.small.model.layers[l] for l in layers])
        ids = torch.tensor(enc.ids_s, device=self.device, dtype=torch.long)[None]
        emb = self.small.get_input_embeddings()(ids)
        emb.requires_grad_(True)
        try:
            out = self.small.model(inputs_embeds=emb, use_cache=False)
            hidden = out.last_hidden_state
            logits = self.small.get_output_embeddings()(hidden)
        finally:
            capture.remove()
        qidx = torch.tensor(enc.qmap, device=self.device, dtype=torch.long)
        sel = logits[0].index_select(0, qidx)          # (N,V)，仍在图里
        logz = torch.logsumexp(sel.float(), dim=-1)
        next_ids = logits[0, :-1].argmax(-1)
        del logits

        ids_row = enc.ids_s
        idx, prob = soft_fn(ids_row, enc.qmap)
        idx_t = torch.tensor(np.asarray(idx), device=self.device, dtype=torch.long)
        p_t = torch.tensor(np.asarray(prob), device=self.device, dtype=torch.float32)
        gathered = sel.gather(-1, idx_t)
        soft_terms = -(p_t * (gathered.float() - logz[:, None])).sum()
        tgt = torch.tensor([ids_row[q + 1] for q in enc.qmap],
                           device=self.device, dtype=torch.long)
        hard_terms = -(sel.gather(-1, tgt[:, None]).squeeze(-1).float() - logz).sum()
        n = max(len(enc.qmap), 1)

        hs = list(capture.slots)
        if any(h is None for h in hs):
            raise RuntimeError("小塔有层没有捕获到输入 hidden")
        g_soft = torch.autograd.grad(soft_terms, hs, retain_graph=True, allow_unused=True)
        g_hard = torch.autograd.grad(hard_terms, hs, allow_unused=True)
        zeros = [torch.zeros_like(h) for h in hs]
        target = [-g if g is not None else z for g, z in zip(g_soft, zeros)]
        response = [
            -g if g is not None else torch.zeros_like(h)
            for g, h in zip(g_hard, hs)
        ]
        values = {
            "hs": [h.detach()[0] for h in hs],
            "target": [d.detach()[0] for d in target],
            "response": [d.detach()[0] for d in response],
            "next_ids": next_ids.detach(),
            "hard": ir_eval.ratio_of(float(hard_terms.item()), n, "nll"),
            "soft": ir_eval.ratio_of(float(soft_terms.item()), n, "nll"),
        }
        del sel, logz, idx_t, p_t, gathered, soft_terms, hard_terms, g_soft, g_hard
        return values

    # ---- 组合校验：可执行注入 ----
    def injection_deltas(
        self,
        enc: Encoding,
        hb: Sequence[torch.Tensor],
        injections: Sequence[Injection],
        tap_slots: Optional[Dict[int, int]] = None,
    ) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        """按对齐位置把每个交换点算成该层输入上的 ``(T,d_small)`` 增量。"""
        import torch
        if not enc.qmap:
            raise RuntimeError("没有对齐位置，无法注入")
        qidx = torch.tensor(enc.qmap, device=self.device, dtype=torch.long)
        bpos = torch.tensor(enc.bmap, device=self.device, dtype=torch.long)
        out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for spec in injections:
            if spec.small_layer in out:
                raise RuntimeError(f"同一层有两个交换点：{spec.small_layer}")
            slot = spec.big_tap if tap_slots is None else tap_slots[spec.big_tap]
            b = hb[slot][0].index_select(0, bpos).float()
            phi = torch.from_numpy(spec.phi).to(b.device)
            mu = torch.from_numpy(spec.mu_b).to(b.device)
            w = torch.from_numpy(spec.w).to(b.device)
            psi = torch.from_numpy(spec.psi).to(b.device)
            delta = ((b - mu) @ phi.T) @ w @ psi          # (P, d_small)
            full = torch.zeros(
                (len(enc.ids_s), delta.shape[1]), device=self.device, dtype=torch.float32
            )
            full.index_copy_(0, qidx, delta)
            out[spec.small_layer] = (full, qidx)
        return out

    def _small_ce(
        self,
        enc: Encoding,
        deltas: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        soft_fn: Optional[SoftFn] = None,
    ) -> Tuple[float, Optional[float], torch.Tensor]:
        """带注入的小塔前向：返回逐位置 mean hard CE、mean soft CE 与一步 argmax。"""
        import numpy as np
        import torch
        handles = []
        for layer, (delta, qidx) in (deltas or {}).items():
            def hook(module, args, kwargs, delta=delta, qidx=qidx):
                del module
                h = kwargs.get("hidden_states")
                if h is None and args:
                    h = args[0]
                new = h.clone()
                new[0].add_(delta.to(new.dtype))
                if kwargs.get("hidden_states") is not None:
                    kwargs["hidden_states"] = new
                    return args, kwargs
                return (new,) + tuple(args[1:]), kwargs

            handles.append(
                self.small.model.layers[layer].register_forward_pre_hook(hook, with_kwargs=True)
            )
        ids = torch.tensor(enc.ids_s, device=self.device, dtype=torch.long)[None]
        emb = self.small.get_input_embeddings()(ids)
        try:
            with torch.no_grad():
                out = self.small.model(inputs_embeds=emb, use_cache=False)
                hidden = out.last_hidden_state
                logits = self.small.get_output_embeddings()(hidden)
        finally:
            for handle in handles:
                handle.remove()
        qidx = torch.tensor(enc.qmap, device=self.device, dtype=torch.long)
        sel = logits[0].index_select(0, qidx)
        logz = torch.logsumexp(sel.float(), dim=-1)
        tgt = torch.tensor(
            [enc.ids_s[q + 1] for q in enc.qmap], device=self.device, dtype=torch.long
        )
        hard = float(-(sel.gather(-1, tgt[:, None]).squeeze(-1).float() - logz).mean().item())
        next_ids = logits[0, :-1].argmax(-1)
        soft = None
        if soft_fn is not None:
            idx, prob = soft_fn(enc.ids_s, enc.qmap)
            idx_t = torch.tensor(np.asarray(idx), device=self.device, dtype=torch.long)
            p_t = torch.tensor(np.asarray(prob), device=self.device, dtype=torch.float32)
            gathered = sel.gather(-1, idx_t)
            # 软目标 CE 是 L2 比值：交公式库 `ratio`（PY-1）。
            soft = ir_eval.ratio_of(
                float((-(p_t * (gathered.float() - logz[:, None])).sum().item())),
                max(len(enc.qmap), 1), "nll")
        del logits, sel, logz
        return hard, soft, next_ids

    def branch(
        self,
        text: str,
        taps: Sequence[int],
        seq_len: int = 384,
        soft_fn: Optional[SoftFn] = None,
    ) -> Dict[str, object]:
        """测一条文本：编码、大塔全部 tap、小塔骨架 CE 与一步预测。"""
        enc = self.encode(text, seq_len)
        if enc.pairs < 8:
            raise RuntimeError(f"对齐位置太少：{enc.pairs}")
        hb = self._big_hidden(enc.ids_b, taps)
        hard, soft, next_ids = self._small_ce(enc, None, soft_fn)
        return {"enc": enc, "hb": hb, "hard": hard, "soft": soft,
                "next_ids": next_ids, "n": enc.pairs,
                "tap_slots": {int(t): i for i, t in enumerate(taps)}}

    def measure_with(
        self,
        branch: Dict[str, object],
        injections: Sequence[Injection],
        soft_fn: Optional[SoftFn] = None,
    ) -> Dict[str, object]:
        """在同一分支上同时注入多个交换点，返回 CE 与逐层实际位移。"""
        enc = branch["enc"]
        hb = branch["hb"]
        deltas = self.injection_deltas(enc, hb, injections, branch.get("tap_slots"))
        hard, soft, _ = self._small_ce(enc, deltas, soft_fn)
        # `delta` 是 `injection_deltas` 返回的 `torch.Tensor`：逐元素平方是**变换**，
        # 不是 L2 读数（标量/向量 IR 通道接不住任意大张量）。这里把返回类型声明抄成
        # 局部标注，闸据此判定（G6）。
        displacement = {}
        for layer, (delta, _) in deltas.items():
            delta: torch.Tensor = delta
            displacement[layer] = float((delta[0] ** 2).sum().item())
        return {"hard": hard, "soft": soft, "displacement_sq": displacement,
                "n": enc.pairs}

    # ---- 单章探针 ----
    def probe(
        self,
        text: str,
        taps: Sequence[int],
        layers: Sequence[int],
        soft_fn: SoftFn,
        seq_len: int = 384,
    ) -> Dict[str, object]:
        import torch
        enc_a = self.encode(text, seq_len)
        if enc_a.pairs < 8:
            raise RuntimeError(f"对齐位置太少：{enc_a.pairs}")
        hb_a = self._big_hidden(enc_a.ids_b, taps)
        a = self._small_grads(enc_a, layers, soft_fn)

        tokens_b = torch.tensor(enc_a.ids_s, device=self.device, dtype=torch.long)
        tokens_b[1:] = a["next_ids"]
        text_b = self.tok_s.decode(tokens_b.tolist(), skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)
        enc_b = self.encode(text_b, seq_len)
        if enc_b.pairs < 8:
            raise RuntimeError(f"自轨迹对齐位置太少：{enc_b.pairs}")
        hb_b = self._big_hidden(enc_b.ids_b, taps)
        b = self._small_grads(enc_b, layers, soft_fn)
        del tokens_b

        qa = torch.tensor(enc_a.qmap, device=self.device, dtype=torch.long)
        ba = torch.tensor(enc_a.bmap, device=self.device, dtype=torch.long)
        qb = torch.tensor(enc_b.qmap, device=self.device, dtype=torch.long)
        bb = torch.tensor(enc_b.bmap, device=self.device, dtype=torch.long)

        def pick_big(slots, idx):
            return [h[0].index_select(0, idx).float() for h in slots]

        def pick_small(items, idx):
            return [x.index_select(0, idx).float() for x in items]

        self.stats["chapters"] += 1
        self.stats["q_tokens"] += len(enc_a.ids_s)
        self.stats["b_tokens"] += len(enc_a.ids_b)
        self.stats["aligned"] += enc_a.pairs
        self.stats["exact_id_same"] += enc_a.exact
        self.stats["b_aligned"] += enc_b.pairs
        self.stats["b_exact_id_same"] += enc_b.exact

        record = {
            "b_a": pick_big(hb_a, ba),
            "b_b": pick_big(hb_b, bb),
            "h_a": pick_small(a["hs"], qa),
            "h_b": pick_small(b["hs"], qb),
            "d_target": pick_small(a["target"], qa),
            "d_response": pick_small(a["response"], qa),
            "d_b": pick_small(b["response"], qb),
            "hard": a["hard"],
            "soft": a["soft"],
            "hard_b": b["hard"],
            "n_a": enc_a.pairs,
            "n_b": enc_b.pairs,
            "align": {
                "q": len(enc_a.ids_s), "b": len(enc_a.ids_b),
                "pairs": enc_a.pairs, "exact": enc_a.exact,
                "b_pairs": enc_b.pairs, "b_exact": enc_b.exact,
            },
        }
        del hb_a, hb_b, a, b
        return record

    def close(self) -> None:
        if self.lora is not None:
            self.lora.remove()
            self.lora = None
