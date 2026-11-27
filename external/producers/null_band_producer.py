#!/usr/bin/env python3
"""null-band-producer (P6)：留出集重复评估 → null band。

`process.compare_fork/persistent` 的缺界硬闸此前没有合法供给路径（P5 缺口）。
本脚本从留出集的**重复评估**产出 null band（噪声底的均值 ± CI），
装配成 process.compare_fork 消费的 ControlSpec。

边界：null band 是**实测噪声底**（不是理论估计）；CI 方法是 bootstrap；
重复次数不足时如实 `undetermined`。

用法：
  python3 external/producers/null_band_producer.py \
      --evaluations eval1.json eval2.json eval3.json \
      --quantity readout.nll --confidence 0.95 --out null-band.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path


def find_values(data: Any, quantity: str) -> list[float]:
    """递归找 `quantity` 命名的数值。"""
    values = []
    if isinstance(data, dict):
        for key, value in data.items():
            if key == quantity and isinstance(value, (int, float)):
                values.append(float(value))
            else:
                values.extend(find_values(value, quantity))
    elif isinstance(data, list):
        for item in data:
            values.extend(find_values(item, quantity))
    return values


def bootstrap_ci(values: list[float], confidence: float, draws: int = 10000) -> tuple:
    """Bootstrap percentile CI for the mean."""
    n = len(values)
    rng = random.Random(42)  # deterministic
    means = []
    for _ in range(draws):
        sample = [values[rng.randint(0, n - 1)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = 1.0 - confidence
    lo = means[int(draws * alpha / 2)]
    hi = means[int(draws * (1 - alpha / 2))]
    return lo, hi


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--evaluations", nargs="+", required=True,
                        help="留出集重复评估 JSON 文件（≥ 2 次）")
    parser.add_argument("--quantity", required=True, help="要提取的量名")
    parser.add_argument("--confidence", type=float, default=0.95, help="CI 置信水平")
    parser.add_argument("--out", required=True, help="null band 输出路径")
    args = parser.parse_args(argv)

    if len(args.evaluations) < 2:
        print("[P6] 重复评估次数 < 2：没有噪声底可估", file=sys.stderr)
        return 1

    values = []
    for path in args.evaluations:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        found = find_values(data, args.quantity)
        if found:
            values.append(sum(found) / len(found))
        else:
            print(f"[P6] {path} 里没有 `{args.quantity}`；不伪造读数", file=sys.stderr)
            return 1

    n = len(values)
    mean = sum(values) / n
    if n < 2:
        print(f"[P6] 有限读数 {n} 条 < 2；噪声底不可估", file=sys.stderr)
        return 1

    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(variance)
    ci_lo, ci_hi = bootstrap_ci(values, args.confidence)

    result = {
        "quantity": args.quantity,
        "n_evaluations": n,
        "mean": mean,
        "sd": sd,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "confidence": args.confidence,
        "raw_values": values,
    }
    out = Path(args.out)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[P6] null band 已写 {out}：mean={mean:.6f} sd={sd:.6f} "
          f"CI({args.confidence})=[{ci_lo:.6f}, {ci_hi:.6f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
