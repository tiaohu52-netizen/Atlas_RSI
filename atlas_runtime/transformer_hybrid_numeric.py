"""微型 Transformer 的数值基元：向量/矩阵运算、RoPE、RMSNorm 与谱界。"""

from __future__ import annotations
import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))

def _vec_add(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [x + y for x, y in zip(a, b)]

def _vec_sub(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [x - y for x, y in zip(a, b)]

def _matvec(m: Sequence[Sequence[float]], v: Sequence[float]) -> List[float]:
    return [_dot(row, v) for row in m]

def _l2_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))

def _fro_norm(m: Sequence[Sequence[float]]) -> float:
    return math.sqrt(sum(x * x for row in m for x in row))

def _softmax(xs: Sequence[float]) -> List[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    denom = sum(exps) or 1.0
    return [e / denom for e in exps]

def _silu(x: float) -> float:
    return x / (1.0 + math.exp(-max(-40.0, min(40.0, x))))

def _rmsnorm(x: Sequence[float], gamma: Sequence[float], eps: float = 1e-6) -> Tuple[List[float], float]:
    mean_sq = sum(v * v for v in x) / max(len(x), 1)
    rms = math.sqrt(mean_sq + eps)
    return [(v / rms) * g for v, g in zip(x, gamma)], rms

def _apply_rope(vec: Sequence[float], pos: int, base: float = 10000.0) -> List[float]:
    """Apply pair-wise 2D rotary position transform (norm-preserving orthogonal map)."""
    dim = len(vec)
    out = list(vec)
    for i in range(0, dim - 1, 2):
        theta = pos * (base ** (-i / float(max(dim, 2))))
        c = math.cos(theta)
        s = math.sin(theta)
        x0, x1 = vec[i], vec[i + 1]
        out[i] = c * x0 - s * x1
        out[i + 1] = s * x0 + c * x1
    return out

def _spectral_bound(m: Sequence[Sequence[float]]) -> float:
    """Guaranteed sound spectral norm upper bound: min(||M||_F, sqrt(||M||_1 * ||M||_inf))."""
    rows = len(m)
    cols = len(m[0]) if rows else 0
    if rows == 0 or cols == 0:
        return 0.0
    fro = _fro_norm(m)
    row_l1 = max(sum(abs(x) for x in row) for row in m)
    col_l1 = max(sum(abs(m[r][c]) for r in range(rows)) for c in range(cols))
    holder = math.sqrt(row_l1 * col_l1)
    return min(fro, holder)

def _rand_mat(rows: int, cols: int, std: float, rng: random.Random) -> List[List[float]]:
    return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]
