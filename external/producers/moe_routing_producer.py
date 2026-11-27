#!/usr/bin/env python3
"""moe-routing-producer (P4)：真实 MoE 路由 → routestat.moe_load 请求。

E7 已接了 moe_load → param_budget 的链路；P4 补上**真实 router logits 的捕获端**：
从 Spark 的前向中提取 MoE 层的 router logits，装配成 moe_load 请求。

两种模式：
  1. --logits <json>：显式声明的 logits 矩阵（T×E；测试/合成用）
  2. --capture <session.json> --tap <tap-id>：从 measurement capture 的 artifact 提取
     （真实前向产出；payload 经 measurement export 解码）

边界：本脚本只做格式转换，不做路由判定；负载 / 容量 / null 由 routestat.moe_load 复算。

用法：
  python3 external/producers/moe_routing_producer.py \
      --logits router-logits.json --model spark --run r1 --out moe-request.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def from_capture(session_path: str, tap_id: str) -> tuple:
    """从 measurement session 的 artifact 提取 logits 张量。"""
    session = json.loads(Path(session_path).read_text(encoding="utf-8"))
    for artifact in session.get("artifacts", []):
        if artifact["id"] == tap_id and artifact.get("payload_path"):
            import numpy as np
            payload = np.fromfile(artifact["payload_path"],
                                  dtype=np.float64 if artifact.get("dtype") == "float64"
                                  else np.float32).astype(np.float64)
            shape = artifact.get("shape", [])
            if len(shape) == 2:
                return payload.reshape(shape), session
            return payload.reshape(1, -1), session
    raise ValueError(f"session 里没有 tap `{tap_id}` 的 payload")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--logits", default=None, help="router logits JSON（T×E 矩阵）")
    parser.add_argument("--capture", default=None, help="measurement session JSON")
    parser.add_argument("--tap", default=None, help="capture 里的 artifact id")
    parser.add_argument("--model", default="spark", help="模型 / 实验对象标识")
    parser.add_argument("--run", default="r1", help="run 名")
    parser.add_argument("--layer", type=int, default=0, help="MoE 层号")
    parser.add_argument("--top-k", type=int, default=2, help="top-k 路由")
    parser.add_argument("--out", required=True, help="moe_load 请求输出路径")
    args = parser.parse_args(argv)

    if args.logits:
        logits = json.loads(Path(args.logits).read_text(encoding="utf-8"))
        if isinstance(logits, dict):
            logits = logits.get("logits", logits.get("matrix", []))
    elif args.capture and args.tap:
        logits, _ = from_capture(args.capture, args.tap)
    else:
        print("[P4] 需要 --logits 或 --capture+--tap", file=sys.stderr)
        return 1

    if not logits:
        print("[P4] logits 为空", file=sys.stderr)
        return 1

    n_tokens = len(logits)
    n_experts = len(logits[0]) if logits else 0
    if n_tokens == 0 or n_experts == 0:
        print(f"[P4] logits 形状异常：{n_tokens}×{n_experts}", file=sys.stderr)
        return 1

    request = {
        "logits": logits,
        "n_experts": n_experts,
        "n_tokens": n_tokens,
        "top_k": min(args.top_k, n_experts),
        "model": args.model,
        "run": args.run,
        "layer": args.layer,
    }
    out = Path(args.out)
    out.write_text(json.dumps(request, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[P4] moe_load 请求已写 {out}："
          f"{n_tokens}×{n_experts} top_k={args.top_k} layer={args.layer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
