#!/usr/bin/env python3
"""kernel-parity-producer (G4)：Triton 内核 vs PyTorch 参考的输出对账边。

Spark 插件的 `spark_triton_attention.py` 自带 CUDA 数值测试（Triton vs PyTorch
参考），但 Atlas 侧无法验证「Triton 输出 = PyTorch 参考」。本脚本把这类对账
接进 `equivalence.divergence`：

    双路径输出（同一输入的两种实现输出；如 Triton 注意力 vs PyTorch 参考）
      → 逐元素/逐 token 前向差异（fd / fe / η）
      → atlas.implementation_equivalence/1 请求 → equivalence.divergence 复算

与 P14（two_path_divergence）的分工：P14 覆盖**谱路径**（SVD 奇异值对账）；
G4 覆盖**任意数值输出对**（注意力张量 / logits / 任意同形状输出）。

边界：
  * 本脚本只做格式装配，不判定等价（verdict 由 equivalence.divergence 复算）；
  * eps_eq 由调用方声明（等价界不是脚本定的）；
  * 输入是**已落盘的双路径输出**（.npy），不是「让脚本跑内核」。

用法：
  python3 external/producers/kernel_parity_producer.py \
      --path-a triton-output.npy --path-b pytorch-reference.npy \
      --eps-eq 1e-3 --definition "spark dspark draft attention" \
      --out divergence.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--path-a", required=True, help="路径 A 输出（.npy；如 Triton 内核）")
    parser.add_argument("--path-b", required=True, help="路径 B 输出（.npy；如 PyTorch 参考）")
    parser.add_argument("--eps-eq", type=float, required=True, help="等价界（调用方声明）")
    parser.add_argument("--definition", default="kernel parity", help="对账对象描述")
    parser.add_argument("--tau-eta", type=float, default=1e-6, help="归因阈值 τ_η")
    parser.add_argument("--tau-fd", type=float, default=1e-6, help="归因阈值 τ_fd")
    parser.add_argument("--algorithm-a", default="triton-kernel")
    parser.add_argument("--algorithm-b", default="pytorch-reference")
    parser.add_argument("--out", required=True, help="equivalence 请求输出路径")
    args = parser.parse_args(argv)

    a = np.load(args.path_a, allow_pickle=False)
    b = np.load(args.path_b, allow_pickle=False)
    if a.shape != b.shape:
        print(f"[G4] 形状不一致：{a.shape} vs {b.shape}", file=sys.stderr)
        return 1
    if a.size == 0:
        print("[G4] 输出为空：没有元素就没有对账", file=sys.stderr)
        return 1
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        print("[G4] 输出含非有限值", file=sys.stderr)
        return 1

    # equivalence 的 LinearSystem 需要 (a, b, xp, xq)：把双路径输出编码成
    # 一个单位系统（A=I, b=path_a），xp=path_a（路径 A 的解），xq=path_b。
    # fd = 2‖xp−xq‖/(‖xp‖+‖xq‖) 就是两条路径的输出分歧。
    n = min(a.size, 4096)  # 单系统上限：大张量切块（首块 + 具名说明）
    flat_a = a.reshape(-1)[:n].astype(np.float64)
    flat_b = b.reshape(-1)[:n].astype(np.float64)
    identity = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    truncated = a.size > n

    request = {
        "schema": "atlas.implementation_equivalence/1",
        "definition": args.definition,
        "path_a": {
            "algorithm": args.algorithm_a,
            "forms_gram": False,
            "orthogonalization": "none",
        },
        "path_b": {
            "algorithm": args.algorithm_b,
            "forms_gram": False,
            "orthogonalization": "none",
        },
        "input_set": [{
            "a": identity,
            "b": flat_a.tolist(),
            "xp": flat_a.tolist(),
            "xq": flat_b.tolist(),
        }],
        "reference_kind": "second_implementation",
        "tau_eta": args.tau_eta,
        "tau_fd": args.tau_fd,
        "eps_eq": args.eps_eq,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(request, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[G4] kernel parity 请求已写 {out}：{a.size} 元素"
          + (f"（截断到前 {n}）" if truncated else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
