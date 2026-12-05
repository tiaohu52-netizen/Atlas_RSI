#!/usr/bin/env python3
"""仓内入口：把主张目录登记处的方法键派发到 formal 包里的义务脚本。

``atlas_runtime/formal/claims_catalog.json`` 的 ``verify_commands`` 登记处按核验方法
各登记一条本入口的命令；主张条目的 ``verify_command`` 逐字取自那份登记处。方法键与
formal 包里真正执行的义务步骤一一对应：

    gate            scripts/formal_gate.sh（整闸八段）
    extraction      scripts/formal_obligations.py --only extraction
    differential    scripts/formal_obligations.py --only mobius
    certificate     scripts/formal_obligations.py --only lean-names,runtime
                    scripts/contract_obligations.py
                    scripts/fiction_obligations.py
                    scripts/rsi_claim_obligations.py
                    scripts/specimen_obligations.py
    compute_result  scripts/formal_obligations.py --only runtime
    dag             scripts/formal_obligations.py --only runtime
    formula         scripts/formula_obligations.py

本入口固定三件运行事实：

  * 检出根取本文件的仓库根（``parents[1]``），作为 ``--root`` 交给每一步；
  * 解释器取本入口自己的 ``sys.executable``，经 ``ATLAS_PYTHON`` 传给子过程；
  * 每一步把本轮结果写成 ``$ATLAS_WORK/formal-verify/<key>/<key>-<step>.json``，
    ``--key gate`` 的整闸按 ``scripts/formal_gate.sh`` 的口径派生发布树里的
    ``conformance_ledger.json`` 与主张目录。

formal 包的位置由 ``ATLAS_FORMAL_ROOT``（或 ``--formal-root``）给出；包内须有
``atlas_map.json``、``conformance_ledger.json``、``scripts/formal_gate.sh`` 与
``scripts/formal_obligations.py``。

用法::

    source env.sh
    export ATLAS_FORMAL_ROOT=<formal-package>
    $ATLAS_PYTHON scripts/formal_verify.py --key extraction
    $ATLAS_PYTHON scripts/formal_verify.py --keys

退出码：0 = 该方法本次的每一步义务都成立；1 = 有步骤失败；2 = formal 包没给、
指错，或方法键未登记。
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OBLIGATIONS = "scripts/formal_obligations.py"
GATE = "scripts/formal_gate.sh"
CONTRACT = "scripts/contract_obligations.py"
FICTION = "scripts/fiction_obligations.py"
RSI = "scripts/rsi_claim_obligations.py"
SPECIMEN = "scripts/specimen_obligations.py"
FORMULA_OBLIGATIONS = "scripts/formula_obligations.py"

#: 方法键 -> 本入口依次执行的（formal 包脚本, 额外参数）。
STEPS = {
    "gate": ((GATE, ()),),
    "extraction": ((OBLIGATIONS, ("--only", "extraction")),),
    "differential": ((OBLIGATIONS, ("--only", "mobius")),),
    "formula": ((FORMULA_OBLIGATIONS, ()),),
    "certificate": (
        (OBLIGATIONS, ("--only", "lean-names,runtime")),
        (CONTRACT, ()),
        (FICTION, ()),
        (RSI, ()),
        (SPECIMEN, ()),
    ),
    "compute_result": ((OBLIGATIONS, ("--only", "runtime")),),
    "dag": ((OBLIGATIONS, ("--only", "runtime")),),
}

REQUIRED = ("atlas_map.json", "conformance_ledger.json", GATE, OBLIGATIONS,
            CONTRACT, FICTION, RSI, SPECIMEN, FORMULA_OBLIGATIONS)


def base_env(interpreter: str) -> dict:
    """子过程环境：formal 包读的两个变量指向本检出与本解释器。"""
    env = dict(os.environ)
    env["ATLAS_ROOT"] = str(ROOT)
    env["ATLAS_PYTHON"] = interpreter
    return env


def formal_root(args) -> Path:
    """``ATLAS_FORMAL_ROOT``（或 ``--formal-root``）给出的 formal 包。"""
    raw = (args.formal_root or os.environ.get("ATLAS_FORMAL_ROOT", "")).strip()
    if not raw:
        sys.stderr.write("ATLAS_FORMAL_ROOT must point at the Atlas formal package\n")
        raise SystemExit(2)
    package = Path(raw)
    missing = [name for name in REQUIRED if not (package / name).is_file()]
    if missing:
        sys.stderr.write("ATLAS_FORMAL_ROOT is not a formal package: %s missing %s\n"
                         % (package, missing))
        raise SystemExit(2)
    return package


def work_root() -> Path:
    """本轮核验的产物根：``ATLAS_WORK``，缺省取检出旁的 ``atlas-work``。"""
    raw = os.environ.get("ATLAS_WORK", "").strip()
    base = Path(raw) if raw else ROOT.parent / "atlas-work"
    return base / "formal-verify"


def step_command(package: Path, key: str, index: int, script: str,
                 extra, ledger_dir: Path, interpreter: str) -> list:
    """一步的命令行：整闸走 bash，其余走解释器 + root/ledger/workdir。"""
    if script.endswith(".sh"):
        return ["bash", str(package / script)]
    ledger = ledger_dir / ("%s-%d.json" % (key, index))
    workdir = ledger_dir / ("work-%s-%d" % (key, index))
    return [interpreter, str(package / script), "--root", str(ROOT),
            *extra, "--ledger", str(ledger), "--workdir", str(workdir)]


def run(key: str, package: Path, interpreter: str) -> int:
    """依次执行该方法键的每一步，返回第一个失败的退出码（全成为 0）。"""
    ledger_dir = work_root() / key
    ledger_dir.mkdir(parents=True, exist_ok=True)
    steps = STEPS[key]
    status = 0
    for index, (script, extra) in enumerate(steps, start=1):
        command = step_command(package, key, index, script, extra,
                              ledger_dir, interpreter)
        print("[%s %d/%d] %s" % (key, index, len(steps),
                                 " ".join(shlex.quote(part) for part in command)))
        code = subprocess.run(command, cwd=str(package),
                              env=base_env(interpreter)).returncode
        print("[%s %d/%d] exit=%d" % (key, index, len(steps), code))
        if code != 0 and status == 0:
            status = code
    print("claim verification %s: %s" % (key, "PASS" if status == 0 else "FAIL"))
    return status


def main(argv) -> int:
    parser = argparse.ArgumentParser(description="Atlas claim verification entry")
    parser.add_argument("--key", default="", help="核验方法键（见 --keys）")
    parser.add_argument("--keys", action="store_true", help="列出登记处的方法键")
    parser.add_argument("--formal-root", default="",
                        help="formal package (or set ATLAS_FORMAL_ROOT)")
    args = parser.parse_args(argv)
    if args.keys:
        for key in sorted(STEPS):
            script, extra = STEPS[key][0]
            print("%-14s %s" % (key, " ".join((script,) + tuple(extra))
                                if extra else script))
        return 0
    if not args.key:
        sys.stderr.write("--key is required (registered: %s)\n"
                         % ", ".join(sorted(STEPS)))
        return 2
    if args.key not in STEPS:
        sys.stderr.write("unregistered verify key: %r (registered: %s)\n"
                         % (args.key, ", ".join(sorted(STEPS))))
        return 2
    package = formal_root(args)
    return run(args.key, package, sys.executable)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
