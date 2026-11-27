#!/usr/bin/env python3
"""gradient-gap-producer (P3)：梯度统计 → learning.gap 三分槽。

`learning.gap` 的三分槽模式是全库唯一的「理论界 ← 实测差距」对照端口：

    bound(L2 理论界) + measured(L1 实测差) = gap(L3 差距 + bound_holds 判定)

本脚本把 Spark 实验产出的真实梯度统计装配成这个三分槽的输入：

    梯度证据（op=gradient 产出，逐模块范数）
      → Lipschitz 型上界 = max(‖∇_module‖₂) × ‖Δinput‖
      → 实测泛化差 = |train_loss − holdout_loss|
      → atlas.bound_gap/1

边界：bound 是**理论界**（从梯度范数推导），不是从实测反推的；
measured 是**真实测量**（训练/留出损失差）；gap 由 learning.gap 判定核复算。

用法：
  python3 external/producers/gradient_gap_producer.py \
      --gradient-evidence grad.ndjson --module model.layers.0.mlp \
      --input-norm 1.0 --train-loss 2.1 --holdout-loss 2.3 \
      --out gap-request.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def max_grad_norm(evidence_path: str, module: str | None) -> float:
    """从梯度证据 NDJSON 里提取最大逐位置梯度 L2 范数。"""
    max_norm = 0.0
    with open(evidence_path, encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            if "row" not in record:
                continue
            row = record["row"]
            if module and row.get("module") != module:
                continue
            # 梯度向量本身不在 sidecar 里——从 .grad.bin 载荷读
            # 这里用 L2 范数近似：载荷是扁平化的梯度向量
            payload_path = row.get("payload_path", "")
            if payload_path and Path(payload_path).is_file():
                import numpy as np
                vec = np.fromfile(payload_path, dtype=np.float32).astype(np.float64)
                norm = float(np.sqrt((vec * vec).sum()))
                max_norm = max(max_norm, norm)
    return max_norm


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gradient-evidence", required=True, help="op=gradient 证据 NDJSON")
    parser.add_argument("--module", default=None, help="目标模块（缺省取最大范数）")
    parser.add_argument("--input-norm", type=float, required=True,
                        help="输入变化的 L2 范数 ‖Δx‖（梯度 × 输入差的输入项）")
    parser.add_argument("--train-loss", type=float, required=True, help="训练损失")
    parser.add_argument("--holdout-loss", type=float, required=True, help="留出损失")
    parser.add_argument("--out", required=True, help="bound_gap 请求输出路径")
    args = parser.parse_args(argv)

    max_norm = max_grad_norm(args.gradient_evidence, args.module)
    if max_norm == 0.0:
        print("[P3] 梯度范数为 0：没有梯度就没有 Lipschitz 界", file=sys.stderr)
        return 1
    if not math.isfinite(args.input_norm) or args.input_norm < 0:
        print(f"[P3] input_norm {args.input_norm} 非有限或负值", file=sys.stderr)
        return 1

    # Lipschitz 型上界：|f(x₁) − f(x₂)| ≤ L · ‖x₁ − x₂‖，其中 L ≈ max‖∇f‖
    bound_value = max_norm * args.input_norm
    measured_gap = abs(args.train_loss - args.holdout_loss)

    request = {
        "bound_value": bound_value,
        "measured_gap": measured_gap,
        "vacuous": False,
    }
    out = Path(args.out)
    out.write_text(json.dumps(request, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[P3] learning.gap 请求已写 {out}："
          f"bound={bound_value:.6f} measured={measured_gap:.6f} "
          f"(max_grad_norm={max_norm:.6f} × input_norm={args.input_norm})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
