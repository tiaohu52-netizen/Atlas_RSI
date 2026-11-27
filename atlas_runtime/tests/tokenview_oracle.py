"""tokenview 的**验证夹具**（原 ``atlas_runtime/tokenview.py`` 的统计部分）。

为什么放在 ``tests/``：这些函数的唯一消费者是 ``test_tokenview.py``，
生产调用方（``probe_tokens.py``）从未落地。它们的作用是**独立复算并交叉校验
Rust 产物**（``atlas tokens`` 的覆盖计数、HF 的 mean loss），不是生产读数——
把它们留在生产模块里，PY-1 会把「独立参照」记成待修债，而把它们改成走 IR
公式又会毁掉交叉校验（Rust 与 Rust 比永远通过）。详见
``work/py1_triage_20261102.md`` A 类与 ``test_tokenview.py`` 的
``NumpyOracleIndependence`` 护栏。

本模块**故意**保留 numpy/torch 侧的派生算术（``counts.sum()`` / ``np.mean`` /
``np.einsum`` 等）：它们是第二个引擎，不是待迁的 L2。
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence

from atlas_runtime.contract.generated import schema_id
from atlas_runtime import ir_eval

try:
    from scipy import stats as _scipy_stats
except Exception:                                   # pragma: no cover - scipy 缺失时
    _scipy_stats = None

SCHEMA_COVERAGE = schema_id("tokens_coverage")
DEFAULT_K = 16
DEFAULT_SEED = 20261021


# --------------------------------------------------------------------- u32 流
def write_u32_stream(path: str, ids: Sequence[int]) -> int:
    """把 token 序列写成 little-endian u32 .bin（与 Rust 端约定一致）。"""
    import numpy as np
    arr = np.asarray(list(ids), dtype="<u4")
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    arr.tofile(path)
    return int(arr.size)


def read_u32_stream(path: str):
    """读 little-endian u32 .bin ⇒ uint32 数组。"""
    import numpy as np
    arr = np.fromfile(path, dtype="<u4")
    return arr.astype(np.uint32, copy=False)


# ------------------------------------------------------- numpy 独立复算（A 类）
def numpy_token_counts(streams: Sequence[Sequence[int]], vocab_size: int):
    """按 token id 计数（与 Rust split_stats 同口径）。"""
    import numpy as np
    counts = np.zeros(int(vocab_size), dtype=np.int64)
    for stream in streams:
        if len(stream) == 0:
            continue
        arr = np.asarray(list(stream), dtype=np.int64)
        counts += np.bincount(arr, minlength=int(vocab_size))
    return counts


def numpy_split_stats(streams: Sequence[Sequence[int]], vocab_size: int,
                      top_k: int = 10) -> Dict[str, Any]:
    """独立复算 Rust 的 SplitStats（含文件边界断开的 bigram）。"""
    import numpy as np
    vocab_size = int(vocab_size)
    counts = numpy_token_counts(streams, vocab_size)
    n_tokens = int(counts.sum())
    n_unique = int((counts > 0).sum())
    hapax = int((counts == 1).sum())
    bigrams: Dict[int, int] = {}
    n_bigrams = 0
    for stream in streams:
        arr = np.asarray(list(stream), dtype=np.int64)
        if arr.size < 2:
            continue
        flat = arr[:-1] * vocab_size + arr[1:]
        uniq, cnt = np.unique(flat, return_counts=True)
        for key, c in zip(uniq.tolist(), cnt.tolist()):
            bigrams[int(key)] = bigrams.setdefault(int(key), 0) + int(c)
        n_bigrams += int(arr.size - 1)
    order = np.lexsort((np.arange(vocab_size), -counts))
    top_ids = [int(i) for i in order[:top_k] if counts[i] > 0]
    top_tokens = [{"id": i, "count": int(counts[i])} for i in top_ids]
    bigram_items = sorted(bigrams.items(), key=lambda kv: (-kv[1], kv[0]))
    top_bigrams = [
        {"a": int(k // vocab_size), "b": int(k % vocab_size), "count": int(c)}
        for k, c in bigram_items[:top_k]
    ]
    max_bigram = bigram_items[0][1] if bigram_items else 0
    return {
        "files": len(streams),
        "n_tokens": n_tokens,
        "n_unique": n_unique,
        "hapax_count": hapax,
        "hapax_ratio": float(hapax / n_unique) if n_unique else 0.0,
        "n_bigrams": n_bigrams,
        "top_bigram_share": float(max_bigram / n_bigrams) if n_bigrams else 0.0,
        "top_tokens": top_tokens,
        "top_bigrams": top_bigrams,
    }


def _check(name: str, py: Any, rust: Any) -> None:
    if py != rust:
        raise ValueError("覆盖交叉校验失败：[%s] numpy=%r ≠ rust=%r" % (name, py, rust))


def cross_check_coverage(py: Dict[str, Any], rust: Dict[str, Any]) -> None:
    """Python（numpy）与 Rust 的覆盖统计必须逐项一致；不一致 ⇒ 大声失败。"""
    if rust.get("schema") != SCHEMA_COVERAGE:
        raise ValueError("Rust 产物 schema=%r ≠ %r" % (rust.get("schema"), SCHEMA_COVERAGE))
    for split in ("train", "holdout"):
        p = py[split]
        r = rust[split]
        for field in ("n_tokens", "n_unique", "hapax_count", "n_bigrams"):
            _check("%s.%s" % (split, field), int(p[field]), int(r[field]))
        for field in ("hapax_ratio", "top_bigram_share"):
            if not math.isclose(float(p[field]), float(r[field]), rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("覆盖交叉校验失败：[%s.%s] numpy=%r ≠ rust=%r"
                                 % (split, field, p[field], r[field]))
        pt = [(int(t["id"]), int(t["count"])) for t in p["top_tokens"]]
        rt = [(int(t["id"]), int(t["count"])) for t in r["top_tokens"]]
        if pt != rt:
            raise ValueError("覆盖交叉校验失败：[%s.top_tokens] numpy=%r ≠ rust=%r"
                             % (split, pt, rt))
        pb = [(int(t["a"]), int(t["b"]), int(t["count"])) for t in p["top_bigrams"]]
        rb = [(int(t["a"]), int(t["b"]), int(t["count"])) for t in r["top_bigrams"]]
        if pb != rb:
            raise ValueError("覆盖交叉校验失败：[%s.top_bigrams] numpy=%r ≠ rust=%r"
                             % (split, pb, rb))


# --------------------------------------------------------------------- 逐 token loss
def token_loss_stats(model, batches: Sequence[Sequence[Sequence[int]]],
                     device: str, vocab_size: int) -> Dict[str, Any]:
    """teacher forcing 逐位置 loss/熵，按 token id 聚合。

    对齐方式与 HF 的 causal LM 相同：位置 t 的 logits 预测输入位置 t+1，
    ``F.cross_entropy(..., reduction="none")`` 保留每个目标 token 的 loss。
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    vocab_size = int(vocab_size)
    count = np.zeros(vocab_size, dtype=np.int64)
    loss_sum = np.zeros(vocab_size, dtype=np.float64)
    entropy_sum = np.zeros(vocab_size, dtype=np.float64)
    n_positions = 0
    total_loss = 0.0
    hf_mean_losses: List[float] = []
    pos_ids: List[np.ndarray] = []
    pos_loss: List[np.ndarray] = []

    for row in batches:
        ids = torch.tensor([list(r) for r in row], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model(input_ids=ids, labels=ids)
            logits = out.logits.float()
        shift = logits[:, :-1, :].reshape(-1, vocab_size)
        tgt = ids[:, 1:].reshape(-1)
        nll = F.cross_entropy(shift, tgt, reduction="none")
        logp = torch.log_softmax(shift, dim=-1)
        ent = -(torch.exp(logp) * logp).sum(dim=-1)
        tgt_np = tgt.detach().cpu().numpy()
        nll_np = nll.detach().cpu().double().numpy()
        ent_np = ent.detach().cpu().double().numpy()
        count += np.bincount(tgt_np, minlength=vocab_size)
        loss_sum += np.bincount(tgt_np, weights=nll_np, minlength=vocab_size)
        entropy_sum += np.bincount(tgt_np, weights=ent_np, minlength=vocab_size)
        pos_ids.append(tgt_np.astype(np.int64, copy=False))
        pos_loss.append(nll_np)
        n_positions += int(tgt_np.size)
        total_loss += float(nll_np.sum())
        if getattr(out, "loss", None) is not None:
            hf_mean_losses.append(float(out.loss.detach()))
        del logits, shift, logp, nll, ent
    return {
        "n_positions": n_positions,
        "mean_loss": float(total_loss / n_positions) if n_positions else None,
        "total_loss": float(total_loss),
        "hf_mean_loss": float(np.mean(hf_mean_losses)) if hf_mean_losses else None,
        "count": count,
        "loss_sum": loss_sum,
        "entropy_sum": entropy_sum,
        "position_ids": (np.concatenate(pos_ids) if pos_ids else np.zeros(0, np.int64)),
        "position_loss": (np.concatenate(pos_loss) if pos_loss
                          else np.zeros(0, np.float64)),
    }


# --------------------------------------------------------------------- 嵌入几何
def kmeans_numpy(x, k: int = DEFAULT_K, seed: int = DEFAULT_SEED,
                 iters: int = 20) -> Dict[str, Any]:
    """numpy 实现的 k-means（k-means++ 初始化 + Lloyd 迭代）。

    float32 计算、float64 累加距离和；固定 seed 下完全确定。
    """
    import numpy as np
    x = np.ascontiguousarray(x, dtype=np.float32)
    n = int(x.shape[0])
    k = int(k)
    if n < k:
        raise ValueError("k-means 需要 n=%d ≥ k=%d" % (n, k))
    rng = np.random.RandomState(int(seed))
    sq = np.einsum("ij,ij->i", x, x, dtype=np.float64)
    centroids = np.empty((k, x.shape[1]), dtype=np.float32)

    first = int(rng.randint(n))
    centroids[0] = x[first]
    d2 = sq - 2.0 * (x @ centroids[0]).astype(np.float64) + float(sq[first])
    d2 = np.clip(d2, 0.0, None)
    for j in range(1, k):
        total = float(d2.sum())
        if not math.isfinite(total) or total <= 0.0:
            idx = int(rng.randint(n))
        else:
            idx = int(rng.choice(n, p=d2 / total))
        centroids[j] = x[idx]
        c_sq = float(np.dot(x[idx].astype(np.float64), x[idx].astype(np.float64)))
        d2 = np.minimum(d2, np.clip(
            sq - 2.0 * (x @ centroids[j]).astype(np.float64) + c_sq, 0.0, None))

    labels = np.full(n, -1, dtype=np.int32)
    prev = None
    n_iter = 0
    converged = False
    for _ in range(int(iters)):
        c_sq = np.einsum("ij,ij->i", centroids, centroids, dtype=np.float64)
        dist = sq[:, None] - 2.0 * (x @ centroids.T).astype(np.float64) + c_sq[None, :]
        labels = np.argmin(dist, axis=1).astype(np.int32)
        n_iter += 1
        if prev is not None and np.array_equal(labels, prev):
            converged = True
            break
        prev = labels.copy()
        for j in range(k):
            members = labels == j
            if bool(members.any()):
                centroids[j] = x[members].mean(axis=0)
    c_sq = np.einsum("ij,ij->i", centroids, centroids, dtype=np.float64)
    dist = sq[:, None] - 2.0 * (x @ centroids.T).astype(np.float64) + c_sq[None, :]
    labels = np.argmin(dist, axis=1).astype(np.int32)
    inertia = float(np.clip(dist[np.arange(n), labels], 0.0, None).sum())
    sizes = [int((labels == j).sum()) for j in range(k)]
    return {
        "labels": labels,
        "centroids": centroids,
        "inertia": inertia,
        "n_iter": n_iter,
        "converged": bool(converged),
        "sizes": sizes,
        "seed": int(seed),
        "k": k,
    }


# --------------------------------------------------------------------- logit lens
def _lens_top(ln_f, head, h, normalized: bool = False):
    """hidden ⇒ final LN ⇒ unembedding ⇒ 每个位置的 top-1（去掉最后一个无 target 的位置）。

    ``normalized=True``：本版 transformers 的 ``hidden_states[-1]`` 已含 final LN
    （实测 ``lm_head(hs[-1])`` 与模型 logits 逐位相等），再套一次 ln_f 会算错；
    中间层的 block 输出才是未归一化的残差流。
    """
    z = h.float() if normalized else ln_f(h.float())
    logits = head(z).float()
    return logits[:, :-1, :].argmax(dim=-1)


def logit_lens(model, batches: Sequence[Sequence[Sequence[int]]],
               device: str, seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """逐层 logit lens：每层 hidden 经 ln_f + lm_head 后的 top-1 与最终层 top-1 的一致率。

    另做打乱层序对照：把 hidden 特征与**错误的深度标签**配对（固定 seed 的置换），
    一致率曲线应失去随层深的单调性（Kendall τ ≈ 0）。
    """
    import numpy as np
    import torch
    ln_f = model.transformer.ln_f
    head = model.lm_head
    agree: Optional[np.ndarray] = None
    target_agree: Optional[np.ndarray] = None
    n_positions = 0
    n_depths = None
    rng = np.random.RandomState(int(seed))
    perm: Optional[np.ndarray] = None
    shuf_agree: Optional[np.ndarray] = None

    for row in batches:
        ids = torch.tensor([list(r) for r in row], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model(input_ids=ids, output_hidden_states=True)
        hs = out.hidden_states
        if n_depths is None:
            n_depths = len(hs)
            agree = np.zeros(n_depths, dtype=np.int64)
            target_agree = np.zeros(n_depths, dtype=np.int64)
            perm = rng.permutation(n_depths)
            shuf_agree = np.zeros(n_depths, dtype=np.int64)
        if len(hs) != n_depths:
            raise ValueError("不同 batch 的 hidden 层数不一致：%d vs %d" % (len(hs), n_depths))
        last = n_depths - 1
        final_top = _lens_top(ln_f, head, hs[last], normalized=True)
        tgt = ids[:, 1:]
        for d in range(n_depths):
            top = _lens_top(ln_f, head, hs[d], normalized=(d == last))
            agree[d] += int((top == final_top).sum())
            target_agree[d] += int((top == tgt).sum())
        for d in range(n_depths):
            src = int(perm[d])
            top = _lens_top(ln_f, head, hs[src], normalized=(src == last))
            shuf_agree[d] += int((top == final_top).sum())
        n_positions += int(final_top.numel())

    if n_positions == 0 or agree is None:
        raise ValueError("logit lens 没有可比较的位置")
    agreement = (agree / float(n_positions)).tolist()
    target_agreement = (target_agree / float(n_positions)).tolist()
    shuffled = (shuf_agree / float(n_positions)).tolist()
    depths = list(range(int(n_depths)))
    first_ge = next((d for d, a in zip(depths, agreement) if a >= 0.5), None)

    # 打乱层的零分布：对一致率序列做 200 次随机置换（等价于把 hidden 与错误的
    # 深度标签配对），看真实 τ 是否落在随机层序之外。固定 seed ⇒ 可复算。
    null_n = 200
    null_taus: List[float] = []
    tau_true = None
    if _scipy_stats is not None:
        tau_true = _scipy_stats.kendalltau(depths, agreement)[0]
        nrng = np.random.RandomState(int(seed) + 1)
        arr = np.asarray(agreement, dtype=np.float64)
        for _ in range(null_n):
            t = _scipy_stats.kendalltau(depths, nrng.permutation(arr))[0]
            if t is not None and math.isfinite(float(t)):
                null_taus.append(float(t))
    null_mean = float(np.mean(null_taus)) if null_taus else None
    null_std = float(np.std(null_taus)) if null_taus else None
    null_abs = np.abs(np.asarray(null_taus, dtype=np.float64)) if null_taus else None
    null_p = None
    if null_abs is not None and tau_true is not None and null_abs.size:
        null_p = float((null_abs >= abs(float(tau_true))).mean())

    return {
        "depths": depths,
        "agreement": [float(x) for x in agreement],
        "target_agreement": [float(x) for x in target_agreement],
        "first_depth_ge_0.5": first_ge,
        "n_positions": n_positions,
        "chance": float(1.0 / int(model.config.vocab_size)),
        "depth_note": ("depth 0 = token embedding 输出；depth d≥1 = 第 d 个 block 输出；"
                       "中间层经 ln_f + lm_head（tied unembedding）；"
                       "depth 12 的 hidden_states[-1] 已含 final LN（本版实测），不再重复套 ln_f"),
        "shuffled": {
            "perm": [int(x) for x in perm],
            "agreement": [float(x) for x in shuffled],
            "mean_agreement": float(np.mean(shuffled)),
            "true_tau": (float(tau_true) if tau_true is not None else None),
            "null": {
                "n_perm": null_n,
                "tau_mean": null_mean,
                "tau_std": null_std,
                "abs_tau_q95": (float(np.quantile(null_abs, 0.95))
                                if null_abs is not None and null_abs.size else None),
                "p_abs_ge_true": null_p,
            },
            "note": ("hidden 特征与错误深度标签配对；一致率的**绝对值**不变"
                     "（只是重排），检验的是随层深排序：随机层序 τ 均值≈0，"
                     "真实曲线应显著偏离该零分布"),
        },
    }
