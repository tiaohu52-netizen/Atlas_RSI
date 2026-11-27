"""atlas_runtime.ngram_table -- 真人 n-gram 候选表，以及「把表挂进模型」的运行时形态

这块回答的是一个具体问题：**加一个 n-gram 表会发生什么**。

三件事：

  1. ``NgramTable.build(rows)``  从语料 token 建表：上下文 → 后继 token 的计数。
     键**精确打包**（token id < 2^31 ⇒ 键无哈希碰撞，不用猜碰撞率）；
     表本身是一个**内容寻址**产物（npz + meta + sha256）⇒ 同一份语料建出的表
     永远同一 digest ⇒ 第三方可复算。
  2. ``plan_guidance(table, ids)``  给一行 token 序列 ⇒ 逐位置的候选集合：
     哪些位置表里有、候选是谁、真值在不在里面。
  3. ``apply_guidance(logits, plan)``  把表挂进模型**自己的输出分布**：

         log p_最终 ∝ (1−lam)·log p_模型 + lam·log p_表

     模型给可达性，表给目标分布；``lam=0`` 只有模型，``lam=1`` 只有表。
     两者都在对数空间里加权 ⇒ 全部有限（不产生 inf），所以联合读数可以做范数/余弦。

**为什么这样就算是「模型自己算」**：联合臂（表 + LoRA）在**同一次前向**里两个干预同时在位，
读数是模型在两个干预下自己吐出来的；交互项是从模型的联合输出上读出来的，
不是两个快照相减得到的（外部减法只能得一阶）。

口径纪律：表的口径（语料来源、n、是否含评测行自己的章节）写进 meta，
由上层写进 bundle 的 caliber ⇒ 不可比的比较被闸挡住。
"""
from __future__ import annotations
from atlas_runtime.py_discipline import default

import hashlib
import io
import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# token id 必须小于 2^31 ⇒ 键可以精确打包（n=2 需 62 位，装得进 int64）
TOKEN_ID_BITS = 31
TOKEN_ID_BASE = 1 << TOKEN_ID_BITS


class NgramTable:
    """上下文 → 后继 token 的计数表。

    内部表示（全部 numpy，内存友好）：
      * ``pair_key`` / ``pair_nxt`` / ``pair_cnt``：去重后的 (上下文, 后继) 对及其次数，按 (key, nxt) 升序
      * ``uniq_key`` / ``start``：唯一上下文及其在 pair 数组里的区间起点（``start[i]..start[i+1]``）
    """

    def __init__(self, pair_key: np.ndarray, pair_nxt: np.ndarray, pair_cnt: np.ndarray,
                 uniq_key: np.ndarray, start: np.ndarray, n: int = 2,
                 meta: Optional[Dict[str, Any]] = None):
        import numpy as np
        self.pair_key = np.asarray(pair_key, dtype=np.int64)
        self.pair_nxt = np.asarray(pair_nxt, dtype=np.int64)
        self.pair_cnt = np.asarray(pair_cnt, dtype=np.int64)
        self.uniq_key = np.asarray(uniq_key, dtype=np.int64)
        self.start = np.asarray(start, dtype=np.int64)
        self.n = int(n)
        self.meta: Dict[str, Any] = dict(meta or {})

    # ------------------------------------------------------------------ 性质
    @property
    def n_keys(self) -> int:
        """唯一上下文数。"""
        return int(self.uniq_key.size)

    @property
    def n_pairs(self) -> int:
        """去重后的 (上下文, 后继) 对数（≥ 键数 ⇒ 同一上下文的不同后继被保留了）。"""
        return int(self.pair_key.size)

    @property
    def n_occurrences(self) -> int:
        """出现总次数（未去重）。

        求和是 L2：交公式库 ``estimator_sum``（PY-1），Python 只交计数数组。
        """
        from atlas_runtime import ir_eval
        return int(ir_eval.evaluate("estimator_sum",
                                    [("x", self.pair_cnt.tolist(), "count")],
                                    out_unit="count"))

    def __len__(self) -> int:
        return self.n_keys

    # ------------------------------------------------------------------ 建表
    @staticmethod
    def pack_key(ctx: Sequence[int], n: Optional[int] = None) -> int:
        """上下文元组 → 精确键（无哈希碰撞）。"""
        vals = [int(c) for c in ctx]
        if n is not None:
            vals = vals[-int(n):]
        if not vals:
            raise ValueError("空上下文")
        for v in vals:
            if v < 0 or v >= TOKEN_ID_BASE:
                raise ValueError("token id 越界（必须 < 2^31）：%r" % (v,))
        key = 0
        for v in vals:
            key = key * TOKEN_ID_BASE + v
        return int(key)

    @classmethod
    def build(cls, rows: Iterable[Sequence[int]], n: int = 2,
              meta: Optional[Dict[str, Any]] = None) -> "NgramTable":
        """从语料行建表。

        ``rows`` 是一串 token 序列；**跨行不建上下文**（一章的结尾不接下一章的开头）。
        """
        import numpy as np
        n = int(n)
        if n < 1 or n > 2:
            raise ValueError("只支持 n ∈ {1,2}（键精确打包要求 token id < 2^31）")
        keys_l: List[np.ndarray] = []
        nxt_l: List[np.ndarray] = []
        n_rows = 0
        n_tokens = 0
        for toks in rows:
            t = np.asarray(toks, dtype=np.int64)
            if t.ndim != 1 or t.size < n + 1:
                continue
            if int(t.max()) >= TOKEN_ID_BASE:
                raise ValueError("token id 越界（必须 < 2^31）")
            n_rows += 1
            n_tokens += int(t.size)
            win = np.lib.stride_tricks.sliding_window_view(t[:-1], n)   # [L-n, n]
            key = win[:, 0].astype(np.int64, copy=True)
            for k in range(1, n):
                key = key * TOKEN_ID_BASE + win[:, k]
            keys_l.append(key)
            nxt_l.append(t[n:])
        if not keys_l:
            raise ValueError("语料太短，建不出表")
        keys = np.concatenate(keys_l)
        nxts = np.concatenate(nxt_l)
        # (key, nxt) 去重计数：打包成结构化数组再 unique（比 axis=0 快很多）
        packed = np.empty(keys.size, dtype=[("k", "<i8"), ("n", "<i8")])
        packed["k"] = keys
        packed["n"] = nxts
        uniq, cnt = np.unique(packed, return_counts=True)
        pk = uniq["k"].astype(np.int64)
        pn = uniq["n"].astype(np.int64)
        uk, starts = np.unique(pk, return_index=True)
        start = np.concatenate([starts, [pk.size]]).astype(np.int64)
        m = dict(meta or {})
        m.update({"n": n, "n_rows": n_rows, "n_tokens": n_tokens,
                  "n_keys": int(uk.size), "n_pairs": int(pk.size),
                  "n_occurrences": int(cnt.sum())})
        return cls(pk, pn, cnt.astype(np.int64), uk, start, n=n, meta=m)

    # ------------------------------------------------------------------ 查表
    def lookup(self, ctx: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        """查一个上下文 ⇒ (后继 token 数组, 次数数组)；没命中就是两个空数组。"""
        import numpy as np
        key = self.pack_key(ctx, n=self.n)
        i = int(np.searchsorted(self.uniq_key, key))
        if i >= self.uniq_key.size or int(self.uniq_key[i]) != key:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        lo = int(self.start[i])
        hi = int(self.start[i + 1])
        return self.pair_nxt[lo:hi], self.pair_cnt[lo:hi]

    def successors(self, ctx: Sequence[int]) -> set:
        nxt, _ = self.lookup(ctx)
        return set(int(x) for x in nxt)

    # ------------------------------------------------------------------ 落盘
    def save(self, path: str) -> str:
        """落盘（npz + meta json），返回内容摘要（sha256）。"""
        import numpy as np
        path = str(path)
        if not path.endswith(".npz"):
            path += ".npz"
        buf = io.BytesIO()
        np.savez_compressed(buf, pair_key=self.pair_key, pair_nxt=self.pair_nxt,
                            pair_cnt=self.pair_cnt, uniq_key=self.uniq_key, start=self.start)
        raw = buf.getvalue()
        with open(path, "wb") as fh:
            fh.write(raw)
        digest = hashlib.sha256(raw).hexdigest()
        meta = dict(self.meta)
        meta["digest"] = "sha256:" + digest
        meta["path"] = os.path.basename(path)
        with open(path[:-4] + ".meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=1)
        self.meta["digest"] = "sha256:" + digest
        return digest

    @staticmethod
    def load(path: str) -> "NgramTable":
        import numpy as np
        path = str(path)
        if not path.endswith(".npz"):
            path += ".npz"
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        meta: Dict[str, Any] = {}
        mp = path[:-4] + ".meta.json"
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as fh:
                meta = json.load(fh)
        return NgramTable(arrays["pair_key"], arrays["pair_nxt"], arrays["pair_cnt"],
                          arrays["uniq_key"], arrays["start"],
                          n=int(meta.get("n", default("n"))), meta=meta)


# --------------------------------------------------------------------- 挂载计划
class GuidancePlan:
    """一行 token 序列上，表给出的逐位置候选。

    ``positions[i]`` 是 **logits 的下标**：``logits[:, pos]`` 预测 ``ids[pos+1]``，
    它的上下文是 ``ids[pos-n+1 : pos+1]``（n 个 token，以 pos 结尾）。
    """

    __slots__ = ("positions", "cands", "probs", "truth_in", "n_positions", "n_hit")

    def __init__(self):
        self.positions: List[int] = []
        self.cands: List[np.ndarray] = []
        self.probs: List[np.ndarray] = []
        self.truth_in = 0
        self.n_positions = 0
        self.n_hit = 0


def plan_guidance(table: NgramTable, ids: Sequence[int]) -> GuidancePlan:
    """给定一行 token 序列 ⇒ 表给出的候选计划（纯 CPU，可单测）。"""
    import numpy as np
    arr = [int(x) for x in ids]
    plan = GuidancePlan()
    n = table.n
    L = len(arr)
    # logits 下标 pos 预测 ids[pos+1] ⇒ 评测位置是 pos ∈ [n-1, L-2]
    for pos in range(n - 1, L - 1):
        plan.n_positions += 1
        ctx = arr[pos - n + 1: pos + 1]
        nxt, cnt = table.lookup(ctx)
        if nxt.size == 0:
            continue
        plan.n_hit += 1
        plan.positions.append(pos)
        plan.cands.append(nxt)
        total = float(cnt.sum())
        plan.probs.append(cnt.astype(np.float64) / max(total, 1e-12))
        if arr[pos + 1] in set(int(x) for x in nxt):
            plan.truth_in += 1
    return plan


def apply_guidance(logits, plans: Sequence[GuidancePlan], lam: float = 0.5,
                   eps: float = 1e-3) -> Dict[str, Any]:
    """把表挂进模型自己的输出分布（**就地**改写 logits），返回记账。

    公式：``logits' = (1−lam)·logits + lam·log q``，其中
      * 候选 token：``q(c) = (1−eps)·p_表(c)``
      * 非候选：``q = eps/(V−|C|)``（有限兜底 ⇒ 不出 inf，范数/余弦可算）
    与之等价于 ``log p' ∝ (1−lam)·log p_模型 + lam·log p_表``（逐位置差一个常数，
    softmax 不受影响）。

    ``lam=0`` ⇒ logits 原样；``lam=1`` ⇒ 分布完全由表决定（纯表对照臂）。
    """
    import torch

    if not (0.0 <= float(lam) <= 1.0):
        raise ValueError("lam 必须在 [0,1]：%r" % (lam,))
    if not (0.0 < float(eps) < 1.0):
        raise ValueError("eps 必须在 (0,1)：%r" % (eps,))

    V = int(logits.shape[-1])
    stats = {"n_positions": 0, "n_hit": 0, "n_truth_in": 0, "n_model_in": 0,
             "n_candidates": 0, "lam": float(lam), "eps": float(eps)}
    for b, plan in enumerate(plans):
        stats["n_positions"] += int(plan.n_positions)     # 被考虑的位置总数
        stats["n_hit"] += int(plan.n_hit)                 # 表里有候选的位置数
        stats["n_truth_in"] += int(plan.truth_in)
        for k, pos in enumerate(plan.positions):
            cand = plan.cands[k]
            prob = plan.probs[k]
            n_c = int(cand.size)
            stats["n_candidates"] += n_c
            row = logits[b, pos]
            am = int(torch.argmax(row).item())
            if am in set(int(x) for x in cand):
                stats["n_model_in"] += 1
            if float(lam) == 0.0:
                continue
            log_q_other = math.log(float(eps) / max(V - n_c, 1))
            cand_t = torch.as_tensor(cand, dtype=torch.long, device=row.device)
            orig = row[cand_t].clone()
            row *= (1.0 - float(lam))
            row += float(lam) * log_q_other
            log_q_c = torch.log(torch.as_tensor((1.0 - float(eps)) * prob,
                                                dtype=row.dtype, device=row.device))
            row[cand_t] = (1.0 - float(lam)) * orig + float(lam) * log_q_c
    return stats


def build_table_from_token_files(paths: Sequence[str], n: int = 2,
                                 scope: str = "train") -> NgramTable:
    """从若干「章 = token id 列表」的 JSON 文件建表。"""
    rows: List[List[int]] = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list):
            raise ValueError("语料文件必须是「章列表」：%s" % p)
        rows.extend([[int(x) for x in r] for r in data])
    meta = {"scope": scope, "sources": [os.path.basename(p) for p in paths]}
    return NgramTable.build(rows, n=n, meta=meta)
