#!/usr/bin/env python3
"""attack-producer (P10)：R1 证据生产链——session 测量 + 声明 expected → attack 请求。

把 proposition.attack 的请求装配从「调用方手拼」升成一条可复算的生产链：

    测量产物（L1 bundle，op=measure / measurement run 产出）
      → 提取 falsifier.measurement 命名的量的读数
      → expected 由调用方声明（--expected；或 --formula 走 atlas compute run 求值）
      → 组装 atlas.proposition_attack/1 请求（含 L1 出处与对象摘要）

边界（与 ATLAS.md 一致）：
  * 本脚本**不伪造测量**：读数必须来自传入的测量产物，提取不到就具名失败；
  * `expected` 是命题的预测值——它是**声明**（公式在声明参数下的取值），
    不是从测量反推的；`--formula` 路径经 `atlas compute run` 求值（公式权威在 Rust）；
  * 攻击请求的 `authority` 是测量事实本身；判定（survived/refuted）由
    `proposition.attack` 的判定核复算，本脚本不预判。

用法：
  python3 external/producers/attack_producer.py \
      --measurement work/measure.json --quantity readout.nll --expected 1.05 \
      --artifact work/measure.json --artifact-digest sha256:... \
      --proposition work/proposition.json --out attack-request.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def find_measured_value(node: Any, quantity: str) -> Optional[float]:
    """在测量产物里找 `quantity` 命名的读数（bundle value / summary / measurement）。"""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == quantity and isinstance(value, (int, float)):
                return float(value)
            found = find_measured_value(value, quantity)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = find_measured_value(item, quantity)
            if found is not None:
                return found
    return None


def sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--measurement", required=True, help="测量产物 JSON（L1 bundle）")
    parser.add_argument("--quantity", required=True, help="falsifier.measurement 命名的量")
    parser.add_argument("--expected", type=float, default=None,
                        help="命题预测值（声明；与 --formula 二选一）")
    parser.add_argument("--formula", default=None,
                        help="登记公式 id（经 atlas compute run 求值；与 --expected 二选一）")
    parser.add_argument("--formula-arguments", default="{}",
                        help="公式实参 JSON（--formula 时的变量绑定）")
    parser.add_argument("--artifact", default=None, help="对象/证据引用（缺省 = 测量产物路径）")
    parser.add_argument("--artifact-digest", default=None, help="对象内容摘要 sha256")
    parser.add_argument("--proposition", required=True, help="命题 JSON（atlas.proposition/1）")
    parser.add_argument("--out", required=True, help="attack 请求输出路径")
    args = parser.parse_args(argv)

    measurement_path = Path(args.measurement)
    measurement = json.loads(measurement_path.read_text(encoding="utf-8"))
    measured = find_measured_value(measurement, args.quantity)
    if measured is None:
        print(f"[P10] 测量产物里没有 `{args.quantity}` 命名的读数；不伪造测量，具名失败",
              file=sys.stderr)
        return 1

    expected = args.expected
    if expected is None and args.formula:
        # 公式权威在 Rust：经 atlas compute run 求值（公式随二进制分发）。
        computation = {
            "schema": "atlas.computation/2",
            "id": "p10-expected",
            "kind": "formula_call",
            "formula": args.formula,
            "arguments": json.loads(args.formula_arguments),
        }
        proc_result = subprocess_run_compute(computation)
        if proc_result is None:
            return 1
        expected = proc_result
    if expected is None:
        print("[P10] 缺 `expected`（或 `--formula`）；命题预测值必须显式声明", file=sys.stderr)
        return 1
    if not isinstance(expected, float):
        expected = float(expected)

    proposition = json.loads(Path(args.proposition).read_text(encoding="utf-8"))
    falsifier = proposition.get("falsifier") or {}
    declared_quantity = falsifier.get("measurement")
    if declared_quantity and declared_quantity != args.quantity:
        print(f"[P10] --quantity `{args.quantity}` 与命题 falsifier 的量 `{declared_quantity}` "
              "不一致；不同判据的测量不能混用", file=sys.stderr)
        return 1

    artifact = args.artifact or str(measurement_path)
    artifact_digest = args.artifact_digest or sha256_file(measurement_path)
    request = {
        "schema": "atlas.proposition_attack_request/1",
        "proposition": proposition,
        "artifact": artifact,
        "artifact_digest": artifact_digest,
        "measurement": {
            "quantity": args.quantity,
            "value": measured,
        },
        "expected": expected,
        "object_axes": {},
        "provenance": {
            "session": "p10-attack-producer",
            "operation": "external:attack_producer",
            "measurement_path": str(measurement_path),
            "measurement_sha256": sha256_file(measurement_path),
            "expected_source": f"declared({args.formula})" if args.formula else "declared(--expected)",
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(request, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[P10] attack 请求已写 {out}：quantity={args.quantity} measured={measured} "
          f"expected={expected}")
    return 0


def subprocess_run_compute(computation: Dict[str, Any]) -> Optional[float]:
    """经 `atlas compute run` 求公式值；公式权威在 Rust（本脚本不写第二份算术）。"""
    import os
    import subprocess
    import tempfile

    atlas = os.environ.get("ATLAS_BIN") or "atlas"
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(computation, handle)
        doc_path = handle.name
    try:
        proc_result = subprocess.run(
            [atlas, "compute", "run", doc_path], capture_output=True, text=True)
    finally:
        os.unlink(doc_path)
    if proc_result.returncode != 0:
        print(f"[P10] compute run 失败：{proc_result.stderr[:400]}", file=sys.stderr)
        return None
    try:
        result = json.loads(proc_result.stdout)
        value = result["value"]["value"]
        return float(value) if not isinstance(value, list) else float(value[0])
    except (KeyError, TypeError, ValueError) as error:
        print(f"[P10] compute run 输出无法提取标量：{error}", file=sys.stderr)
        return None


if __name__ == "__main__":
    sys.exit(main())
