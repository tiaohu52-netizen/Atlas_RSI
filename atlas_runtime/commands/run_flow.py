#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_flow.py —— 执行 Atlas 计算计划（**先 Rust 校验，后 Python 执行**）。


退出码：
  0 = 计划执行完成（决策 accept 或被拒绝都算完成；看 receipt / next_action）
  1 = 执行失败 / 环境错误
  2 = Rust validator 拒绝计划（receipt 原样打印；绝不执行）

产物只有一个：`<out>/run_receipt.json`（`atlas.plan.run/1`，原子写入）。

**本模块不是第二进程入口**（设计 §3.2 PY-8：Python 只有一个进程入口 = worker，由 ``atlas`` 调起）：
不解析 argv、没有 argparse。这是**执行类**命令的函数形态（typed 入参 + 可调用函数）：
命令行表面属于唯一的 ``atlas`` 二进制，落地形态是 worker op
（``atlas`` ⇒ ``python/atlas_worker.py``）；待迁 op 清单见
``work/ir_python_standard_20261101/retired/MANIFEST.md``。
调用形态：``main(RunFlowArgs(...)) -> int``（int 是退出码语义：0 成功 / 非 0 明确失败；
2 = Rust validator 拒绝，这个状态由本函数返回，调用方（worker / CLI）原样透出）。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Optional
import sys
import time

from atlas_runtime import paths as _paths      # 机器相关路径的唯一解析处

ROOT = str(_paths.project_root())
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from atlas_runtime import flow                                            # noqa: E402


def _dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)



@dataclass(frozen=True)
class RunFlowArgs:
    """执行 atlas.plan/1：先由 Rust 校验，再由 Python 侧执行。

    ``plan`` / ``out`` / ``device`` 必须由调用方给出（不设默认设备）。
    ``bin`` 只是**定位唯一 atlas 二进制**：默认沿用 :data:`flow.DEFAULT_BIN`
    （环境变量 ``ATLAS_BIN`` 可覆盖），不是本模块自定的口径。
    """
    plan: str
    out: str
    device: str
    bin: str = flow.DEFAULT_BIN
    corpus: Optional[str] = None


def _invocation(a: RunFlowArgs) -> list:
    """执行收据里的 ``argv`` 字段：记录**这次真的被要求做什么**（typed 入参的折平），
    而不是伪造一条命令行。缺值的可选项不写进去（缺失保持缺失，不补默认）。"""
    parts = ["atlas model run-flow"]
    for k, v in asdict(a).items():
        if v is None:
            continue
        parts.append("--%s=%s" % (k.replace("_", "-"), v))
    return parts


def main(a: RunFlowArgs) -> int:
    """跑一份 atlas.plan/1；返回退出码语义（0 完成 / 1 失败 / 2 Rust validator 拒绝）。"""

    t0 = time.time()
    try:
        plan = flow.load_plan(a.plan)
    except Exception as exc:                       # noqa: BLE001
        print("[fail] 读取计划失败：%s" % (exc,), file=sys.stderr)
        return 1

    # ---- 1) Rust validator 是权威 ----
    try:
        validator = flow.validate_plan_with_rust(a.plan, bin_path=a.bin)
    except flow.PlanRejected as exc:
        if exc.receipt is not None:
            print(_dump(exc.receipt), file=sys.stderr)
        print("[rejected] %s" % (exc,), file=sys.stderr)
        return 2
    except Exception as exc:                       # noqa: BLE001
        print("[fail] validator 无法完成：%s" % (exc,), file=sys.stderr)
        return 1
    print("[validate] status=%s plan_sha256=%s"
          % (flow._receipt_status(validator),
             (validator.get("plan_sha256") or flow.plan_sha256(a.plan))[:16]),
          flush=True)

    # ---- 2) 执行 ----
    try:
        ex = flow.Executor(plan, plan_path=a.plan, device=a.device,
                           argv=_invocation(a),
                           corpus_path=a.corpus, bin_path=a.bin)
        receipt = ex.execute(validator)
        path = flow.write_json_atomic(os.path.join(a.out, "run_receipt.json"), receipt)
    except Exception as exc:                       # noqa: BLE001
        import traceback
        print("[fail] 执行失败：%s\n%s" % (exc, traceback.format_exc()),
              file=sys.stderr)
        return 1

    # ---- 3) 摘要 ----
    print("[run] status=%s wall=%.1fs actual_forward=%d/%d"
          % (receipt["status"], receipt["wall_seconds"],
             receipt["budget"]["actual_forward"],
             receipt["budget"]["planned_forward"]), flush=True)
    for nid, rec in receipt["nodes"].items():
        print("  %-10s %-10s %s" % (nid, rec["status"],
                                    json.dumps(rec.get("outputs"),
                                               ensure_ascii=False)[:240]),
              flush=True)
    for skip in receipt["skipped"]:
        print("  [skipped] %s: %s" % (skip["node"], skip["reason"]), flush=True)
    delta_rec = (receipt["nodes"].get("delta") or {}).get("outputs", {}).get("delta")
    if delta_rec:
        print("[delta] delta=%.6g ci=[%.6g, %.6g] p=%.6g alpha=%.6g n=%d"
              % (delta_rec["delta"], delta_rec["ci_low"], delta_rec["ci_high"],
                 delta_rec["p"], delta_rec["alpha"], delta_rec["n_pairs"]),
              flush=True)
    dec = flow.has_decision(receipt)
    if dec is not None:
        print("[decision] accept=%s %s" % (dec["accept"], dec["reason"]), flush=True)
    if receipt.get("next_action"):
        print("[next] %s" % json.dumps(receipt["next_action"],
                                       ensure_ascii=False), flush=True)
    print("[receipt] %s（总用时 %.1fs）" % (path, time.time() - t0), flush=True)
    return 0 if receipt["status"] == "ok" else 1
