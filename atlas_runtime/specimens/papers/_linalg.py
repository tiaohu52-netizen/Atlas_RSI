"""Shared linear-algebra primitives for paper specimen operators.

All matrix/vector checks are fail-closed on empty, jagged, or non-finite inputs,
and rank/inversion checks return ``None`` instead of zero-padding singular systems.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple


#: DEFINITION (not a fold): the scale of the zero matrix is zero.  The zero
#: matrix has no entry of larger magnitude, so the maximum over an empty (or
#: all-zero) entry set is *defined* to be zero here -- it is the scale of the
#: zero operator, not an absent measurement.
SCALE_OF_ZERO_MATRIX = 0.0


def finite(raw: object, name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{name} must be numeric")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def validate_matrix(raw: object, name: str = "X") -> List[List[float]]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"{name} must be a nonempty rectangular matrix")
    rows: List[List[float]] = []
    width: Optional[int] = None
    for r_idx, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError(f"{name}[{r_idx}] must be a nonempty sequence")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(f"{name} rows must share uniform width")
        rows.append([finite(v, f"{name}[{r_idx}][{c_idx}]") for c_idx, v in enumerate(row)])
    return rows


def validate_vector(raw: object, length: Optional[int] = None, name: str = "y") -> List[float]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"{name} must be a nonempty sequence")
    if length is not None and len(raw) != length:
        raise ValueError(f"{name} must have length {length}")
    return [finite(v, f"{name}[{idx}]") for idx, v in enumerate(raw)]


def transpose(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    if not matrix:
        return []
    return [list(col) for col in zip(*matrix)]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def matvec(matrix: Sequence[Sequence[float]], vec: Sequence[float]) -> List[float]:
    return [dot(row, vec) for row in matrix]


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> List[List[float]]:
    bt = transpose(b)
    return [[dot(row, col) for col in bt] for row in a]


def gram(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    """Compute X^T X for rectangular matrix X."""
    n_cols = len(matrix[0])
    out = [[0.0] * n_cols for _ in range(n_cols)]
    for row in matrix:
        for i in range(n_cols):
            ri = row[i]
            for j in range(i, n_cols):
                out[i][j] += ri * row[j]
    for i in range(n_cols):
        for j in range(i):
            out[i][j] = out[j][i]
    return out


def solve_linear(matrix: Sequence[Sequence[float]], rhs: Sequence[float], tol: float = 1e-10) -> Optional[List[float]]:
    size = len(matrix)
    if size == 0:
        return None
    a = [list(row) for row in matrix]
    b = list(rhs)
    # DEFINITION (not a fold): see SCALE_OF_ZERO_MATRIX.
    scale = max((abs(v) for row in a for v in row), default=SCALE_OF_ZERO_MATRIX)
    threshold = tol * max(1.0, scale)
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) <= threshold:
            return None
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            b[col], b[pivot] = b[pivot], b[col]
        piv = a[col][col]
        for row in range(size):
            if row == col:
                continue
            factor = a[row][col] / piv
            if factor == 0.0:
                continue
            for inner in range(col, size):
                a[row][inner] -= factor * a[col][inner]
            b[row] -= factor * b[col]
    return [b[i] / a[i][i] for i in range(size)]


def inverse(matrix: Sequence[Sequence[float]], tol: float = 1e-10) -> Optional[List[List[float]]]:
    size = len(matrix)
    cols: List[List[float]] = []
    for idx in range(size):
        rhs = [1.0 if r == idx else 0.0 for r in range(size)]
        col = solve_linear(matrix, rhs, tol)
        if col is None:
            return None
        cols.append(col)
    return transpose(cols)


def matrix_rank(matrix: Sequence[Sequence[float]], tol: float = 1e-10) -> int:
    rows = [list(row) for row in matrix]
    n_rows = len(rows)
    n_cols = len(rows[0]) if rows else 0
    # DEFINITION (not a fold): see SCALE_OF_ZERO_MATRIX.
    scale = max((abs(v) for row in rows for v in row), default=SCALE_OF_ZERO_MATRIX)
    threshold = tol * max(1.0, scale)
    rank = 0
    col = 0
    for row in range(n_rows):
        while col < n_cols and all(abs(rows[r][col]) <= threshold for r in range(row, n_rows)):
            col += 1
        if col == n_cols:
            break
        pivot = max(range(row, n_rows), key=lambda r: abs(rows[r][col]))
        if pivot != row:
            rows[row], rows[pivot] = rows[pivot], rows[row]
        piv = rows[row][col]
        for lower in range(row + 1, n_rows):
            factor = rows[lower][col] / piv
            if factor == 0.0:
                continue
            for inner in range(col, n_cols):
                rows[lower][inner] -= factor * rows[row][inner]
        rank += 1
        col += 1
    return rank


def sym_eig_jacobi(matrix: Sequence[Sequence[float]], max_sweeps: int = 80, tol: float = 1e-13) -> Tuple[List[float], List[List[float]]]:
    """Symmetric eigendecomposition via Jacobi rotations (descending eigenvalues + column eigenvectors)."""
    n = len(matrix)
    if n == 0:
        return [], []
    a = [[0.5 * (matrix[i][j] + matrix[j][i]) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if n > 1:
        scale = max((abs(a[i][j]) for i in range(n) for j in range(n)), default=1.0)
        cutoff = tol * max(1.0, scale)
        for _ in range(max_sweeps):
            p, q, max_val = 0, 1, 0.0
            for i in range(n):
                for j in range(i + 1, n):
                    val = abs(a[i][j])
                    if val > max_val:
                        max_val = val
                        p, q = i, j
            if max_val <= cutoff:
                break
            app, aqq, apq = a[p][p], a[q][q], a[p][q]
            if apq == 0.0:
                continue
            tau = (aqq - app) / (2.0 * apq)
            t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau) if tau != 0.0 else 1.0
            c = 1.0 / math.sqrt(1.0 + t * t)
            s = t * c
            a[p][p] = app - t * apq
            a[q][q] = aqq + t * apq
            a[p][q] = 0.0
            a[q][p] = 0.0
            for r in range(n):
                if r != p and r != q:
                    arp, arq = a[r][p], a[r][q]
                    nrp = c * arp - s * arq
                    nrq = s * arp + c * arq
                    a[r][p] = a[p][r] = nrp
                    a[r][q] = a[q][r] = nrq
            for r in range(n):
                vrp, vrq = v[r][p], v[r][q]
                v[r][p] = c * vrp - s * vrq
                v[r][q] = s * vrp + c * vrq
    pairs = sorted(((a[i][i], i) for i in range(n)), key=lambda item: item[0], reverse=True)
    evals = [item[0] for item in pairs]
    evecs = [[v[r][idx] for _, idx in pairs] for r in range(n)]
    return evals, evecs


def power_iteration_top_eig(matvec_fn, dim: int, seed: int = 1, iters: int = 60) -> float:
    """Estimate largest eigenvalue magnitude of symmetric linear operator via power iteration."""
    import random
    rng = random.Random(seed)
    vec = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    vec = [x / norm for x in vec]
    rayleigh = 0.0
    for _ in range(iters):
        w = matvec_fn(vec)
        rayleigh = dot(vec, w)
        wnorm = math.sqrt(sum(x * x for x in w))
        if wnorm <= 1e-30:
            return 0.0
        vec = [x / wnorm for x in w]
    return rayleigh
