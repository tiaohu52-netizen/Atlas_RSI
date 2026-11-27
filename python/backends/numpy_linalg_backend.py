#!/usr/bin/env python3
"""numpy-linalg-backend：显式矩阵的 SVD / 对称特征分解（P2 大矩阵谱后端）。

`weights.spectrum` 的 Rust Jacobi 内核对短边 >64 的矩阵如实 `needs_backend`
（避免在 Rust 侧造大矩阵库）；本后端就是那个回流边的 numpy 实现：请求给一个
显式矩阵文件（`.npy`，float64），返回奇异值 / 特征值（含可选向量）。
确定性、容差、numpy 版本与输入摘要全部进 provenance——
`weights.spectrum` 的 Rust 默认不改（决策门：先实测短边 ≥192 的真实权重再定）。

**它不是进程入口**（PY-8）：请求由唯一入口 ``python/atlas_worker.py`` 读入，
经 ``worker_op_backend`` 按本模块声明的 quantity 找到这里；调起路径只有
``atlas backend run``。numpy 缺失时模块导入失败会进 `_load_errors`（诚实可见）。
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict

from worker_protocol import schema_id

#: 显式协议默认：对称性核对容差（文档化的协议默认，不是缺值折叠——
#: 缺失时用它是「声明过的口径」，与 PY-6 禁的「没声明补 0」是两回事）。
DEFAULT_SYMMETRY_TOL = 1e-10

MATRIX_QUANTITIES = ("matrix.svd", "matrix.eigh")


def digest(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def load_matrix(request: Dict[str, Any], what: str):
    """按请求的 `uri` 读 `.npy` float64 矩阵；错 dtype / 非有限具名拒绝。"""
    import numpy as np

    path = Path(matrix_uri_of(request))
    if not path.is_file():
        raise ValueError(f"{what}: `{path}` 不是可读文件")
    matrix = np.load(path, allow_pickle=False)  # numpy 由调用处懒加载导入
    if matrix.dtype != np.float64:
        raise ValueError(
            "matrix dtype 必须是 float64（后端口径），得到 %s；请在采集侧转换"
            % matrix.dtype
        )
    if matrix.ndim != 2:
        raise ValueError("matrix 必须是二维（得到 %d 维）" % matrix.ndim)
    if not np.isfinite(matrix).all():
        raise ValueError("matrix 含非有限值（NaN/Inf）：谱分解对它无定义，不猜")
    return matrix


def base_result(request: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema": schema_id("backend_result"),
        "identity": {"backend": request.get("backend"), "quantity": request.get("quantity"),
                     "pathway": request.get("pathway")},
        "provenance": {"backend": request.get("backend"), "backend_kind": "exec",
                       "transport": "exec", "meta": {}},
        "meta": {},
    }


def matrix_uri_of(request: Dict[str, Any]) -> str:
    uri = (request.get("model") or {}).get("uri")
    legacy = (request.get("matrix") or {}).get("uri")
    if uri and legacy and uri != legacy:
        raise ValueError("model.uri 与旧 matrix.uri 指向不同的矩阵")
    uri = uri or legacy
    if not uri:
        raise ValueError("矩阵请求缺 model.uri")
    return str(uri)


def svd(request: Dict[str, Any]) -> Dict[str, Any]:
    """`matrix.svd`：显式矩阵 → 降序奇异值（+ 可选 U/Vh 向量载荷）。"""
    import numpy as np

    result = base_result(request)
    try:
        matrix = load_matrix(request, "svd")
        want_vectors = bool((request.get("params") or {}).get("with_vectors"))
        # deterministic：numpy SVD 是确定性 LAPACK 调用（同输入同输出同环境）；
        # 奇异值降序排列由 numpy 保证。
        # numpy 约定：svd 返回 (u, s, vh)——s 是降序奇异值向量，别把 U 当成谱。
        u, singular_values, vh = np.linalg.svd(matrix, full_matrices=False)
        values = [float(scalar) for scalar in np.asarray(singular_values).reshape(-1)]
        if any(not np.isfinite(value) for value in values):
            raise ValueError("SVD 产生非有限奇异值（输入病态到数值不可用）")
        meta = {
            "estimator": "numpy.linalg.svd (LAPACK, full_matrices=False)",
            "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
            "matrix_sha256": digest(Path(matrix_uri_of(request))),
            "numpy_version": np.__version__,
            "determinism": "same input + same environment → bitwise identical",
            "ordering": "descending (numpy guarantee)",
        }
        result.update(status="ok", value=values, unit="matrix_scale")
        result["meta"] = meta
        if want_vectors:
            payloads = {
                "u": np.ascontiguousarray(u).astype(np.float64),
                "vh": np.ascontiguousarray(vh).astype(np.float64),
            }
            result["meta"]["vectors"] = {
                name: {"dtype": "float64", "shape": list(payload.shape)}
                for name, payload in payloads.items()
            }
            result["vectors"] = {
                name: payload.tolist() for name, payload in payloads.items()
            }
    except Exception as exc:
        result.update(status="error", reason=f"{type(exc).__name__}: {exc}")
    return result


def eigh(request: Dict[str, Any]) -> Dict[str, Any]:
    """`matrix.eigh`：对称矩阵 → 升序特征值（+ 可选特征向量载荷）。

    对称性由调用方声明 + 数值核对（‖A−Aᵀ‖ ≤ `symmetry_tol`；缺省用
    [`DEFAULT_SYMMETRY_TOL`]——显式协议默认，不是缺值折叠）；非对称即具名拒绝
    ——不悄悄按单侧算。
    """
    import numpy as np

    result = base_result(request)
    try:
        matrix = load_matrix(request, "eigh")
        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError(
                "eigh 只吃方阵（得到 %d×%d）；矩形矩阵请走 matrix.svd"
                % (matrix.shape[0], matrix.shape[1])
            )
        params = request.get("params") or {}
        declared_tol = params.get("symmetry_tol")
        symmetry_tol = DEFAULT_SYMMETRY_TOL if declared_tol is None else float(declared_tol)
        asymmetry = float(np.abs(matrix - matrix.T).max())
        if asymmetry > symmetry_tol:
            raise ValueError(
                "matrix 非对称（max|A−Aᵀ| = %g > tol %g）；eigh 只吃对称矩阵，"
                "不悄悄按单侧算" % (asymmetry, symmetry_tol)
            )
        want_vectors = bool(params.get("with_vectors"))
        # deterministic：对称 Jacobi（LAPACK dsyevd），同输入同环境逐位一致。
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        values = [float(value) for value in eigenvalues]
        if any(not np.isfinite(value) for value in values):
            raise ValueError("eigh 产生非有限特征值（输入病态到数值不可用）")
        meta = {
            "estimator": "numpy.linalg.eigh (LAPACK dsyevd)",
            "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
            "matrix_sha256": digest(Path(matrix_uri_of(request))),
            "numpy_version": np.__version__,
            "symmetry_tol": symmetry_tol,
            "max_asymmetry": asymmetry,
            "determinism": "same input + same environment → bitwise identical",
            "ordering": "ascending (numpy eigh guarantee)",
        }
        result.update(status="ok", value=values, unit="matrix_scale")
        result["meta"] = meta
        if want_vectors:
            vectors = np.ascontiguousarray(eigenvectors).astype(np.float64)
            result["meta"]["vectors"] = {
                "eigenvectors": {"dtype": "float64", "shape": list(vectors.shape)}
            }
            result["vectors"] = {"eigenvectors": vectors.tolist()}
    except Exception as exc:
        result.update(status="error", reason=f"{type(exc).__name__}: {exc}")
    return result


CAPABILITIES = [
    ("matrix.svd", svd),
    ("matrix.eigh", eigh),
]


def declare(handlers) -> None:
    """把本后端实现的量登记进 worker 的能力注册表。"""
    for quantity, implementation in CAPABILITIES:
        handlers.register(quantity, implementation, source="numpy-linalg")
