#!/usr/bin/env python3
"""trajectory-producer (P5)：训练循环逐步读数 → atlas.trajectory/2。

`train_observed.py` 每隔 K 步在留出集上跑通用执行器，产出多量学习曲线。
本脚本把这些逐步读数装配成 `atlas.trajectory/2` 产物，供
`training_dynamics`（grok_lag/stability_track/collapse）和
`prescribe.audit`（ρ/κ/分叉/饱和）消费。

边界：本脚本只做格式装配，不做任何统计判定；
学习曲线的形态判定由 training_dynamics 的判定核复算。

用法：
  python3 external/producers/trajectory_producer.py \
      --curve train-curve.json --model spark-4b --quantity readout.nll \
      --out trajectory.json
curve JSON 形如：
  {"steps": [{"step": 0, "loss": 2.5, "hit": 0.1},
             {"step": 25, "loss": 2.1, "hit": 0.15}, ...]}
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--curve", required=True, help="训练曲线 JSON（逐步读数）")
    parser.add_argument("--model", required=True, help="模型 / 实验对象标识")
    parser.add_argument("--quantity", required=True, help="主量名（如 readout.nll）")
    parser.add_argument("--unit", default="nat/token", help="主量单位")
    parser.add_argument("--out", required=True, help="trajectory 输出路径")
    args = parser.parse_args(argv)

    curve = json.loads(Path(args.curve).read_text(encoding="utf-8"))
    steps = curve.get("steps") or curve.get("curve") or []
    if not steps:
        print("[P5] 训练曲线没有任何步；空轨迹没有判定力", file=sys.stderr)
        return 1

    observations = []
    for entry in steps:
        step = entry.get("step", entry.get("step_index", 0))
        value = entry.get("loss", entry.get("value", entry.get(args.quantity.split(".")[-1])))
        if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
            continue
        observations.append({
            "step": int(step),
            "quantity": args.quantity,
            "unit": args.unit,
            "value": float(value),
        })

    if len(observations) < 2:
        print(f"[P5] 有限读数 {len(observations)} 条 < 2：轨迹至少要两个点才能判定趋势",
              file=sys.stderr)
        return 1

    trajectory = {
        "schema": "atlas.trajectory/2",
        "model": args.model,
        "quantity": args.quantity,
        "unit": args.unit,
        "n_observations": len(observations),
        "observations": observations,
    }
    out = Path(args.out)
    out.write_text(json.dumps(trajectory, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[P5] trajectory 已写 {out}：{len(observations)} 步 "
          f"(step {observations[0]['step']} → {observations[-1]['step']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
