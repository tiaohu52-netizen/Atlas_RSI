#!/usr/bin/env python3
"""two-path-divergence (P14)：同一矩阵的双实现谱 → equivalence.divergence 请求。

`equivalence.divergence` 的 xp/xq 此前只能调用方声明——两条实现路径的真实输出
生产（P14）空缺。本脚本用**已接线的双路径**补上（谱族样板）：

    路径 A：Rust Jacobi SVD（`atlas component invoke weights.spectrum`）
    路径 B：numpy LAPACK SVD（`matrix.svd` numpy-linalg 后端，E11 同源）
      → 两条奇异值向量 → xp/xq 归一化 → equivalence.divergence 请求

边界：
  * 两条路径都是**已注册的实现**（Rust 内核 / numpy-linalg 后端），不是临时算术；
  * 输出长度不一致时以短边对齐截断（奇异值个数 = min(rows,cols)），偏差如实声明；
  * 本脚本产 xp/xq **读数**，等价判定由 `equivalence.divergence` 复算
    （eps_eq 由调用方声明）。

用法：
  python3 external/producers/two_path_divergence.py --matrix matrix.npy \
      --tolerance 1e-10 --entropy-floor 1e-12 --top-k 3 --eps-eq 1e-3 --out divergence.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--matrix", required=True, help="float64 .npy 矩阵")
    parser.add_argument("--tolerance", type=float, default=1e-10, help="谱口径：数值秩相对容差")
    parser.add_argument("--entropy-floor", type=float, default=1e-12, help="谱口径：熵概率下限")
    parser.add_argument("--top-k", type=int, default=3, help="谱口径：top-k 能量计数")
    parser.add_argument("--eps-eq", type=float, default=1e-3, help="等价界（调用方声明）")
    parser.add_argument("--out", required=True, help="divergence 请求输出路径")
    args = parser.parse_args(argv)

    import os

    atlas = os.environ.get("ATLAS_BIN") or "atlas"
    matrix = np.load(args.matrix, allow_pickle=False)
    if matrix.dtype != np.float64:
        print("[P14] matrix 必须是 float64（后端口径）", file=sys.stderr)
        return 1
    if not np.isfinite(matrix).all():
        print("[P14] matrix 含非有限值", file=sys.stderr)
        return 1

    # 路径 A：Rust Jacobi SVD（weights.spectrum）
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        request = {"matrix": matrix.reshape(-1).tolist(), "rows": int(matrix.shape[0]),
                   "cols": int(matrix.shape[1]),
                   "relative_tolerance": args.tolerance,
                   "entropy_floor": args.entropy_floor, "top_k": args.top_k}
        json.dump({"operation": "weights.spectrum",
                   "inputs": {"request": {"kind": "inline",
                                          "value": {"schema": "atlas.weight_spectrum_request/1",
                                                    "value": request}}}}, handle)
        spec_doc = handle.name
    try:
        proc_result = subprocess.run([atlas, "component", "invoke", spec_doc],
                                     capture_output=True, text=True)
        if proc_result.returncode != 0:
            # 短边 > 64 时 Rust 如实 NeedsBackend —— 这正是 numpy 后端的回流场景：
            # 路径 A 可以后端化，但本样板的路径 A 取 Rust 内核可算的形状。
            print(f"[P14] weights.spectrum 失败：{proc_result.stderr[:300]}", file=sys.stderr)
            return 1
        rust_spectrum = json.loads(proc_result.stdout)["output"]["value"]["singular_values"]
    finally:
        os.unlink(spec_doc)

    # 路径 B：numpy LAPACK SVD（同 `matrix.svd` 后端实现，本地等价调用）
    numpy_singular = np.linalg.svd(matrix, compute_uv=False)
    numpy_singular = np.asarray(numpy_singular).reshape(-1).tolist()

    # 对齐：奇异值个数 = min(rows, cols)；截断到公共长度（差异如实进 meta）。
    n = min(len(rust_spectrum), len(numpy_singular))
    xp = [float(value) for value in rust_spectrum[:n]]
    xq = [float(value) for value in numpy_singular[:n]]
    truncated = (len(rust_spectrum) != len(numpy_singular)) or (n != len(rust_spectrum))

    request = {
        "schema": "atlas.divergence_request/1",
        "xp": xp,
        "xq": xq,
        "eps_eq": args.eps_eq,
        "provenance": {
            "path_a": f"rust jacobi (atlas weights.spectrum, kernel={spec_doc})",
            "path_b": "numpy lapack svd (matrix.svd backend semantics)",
            "matrix": args.matrix,
            "n_aligned": n,
            "truncated": truncated,
        },
    }
    out = Path(args.out)
    out.write_text(json.dumps(request, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[P14] 双路径输出已写 {out}：n={n} 截断={truncated} "
          f"xp[:3]={[round(v, 6) for v in xp[:3]]} xq[:3]={[round(v, 6) for v in xq[:3]]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
