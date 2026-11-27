"""归属表的**双向**核对：Python 侧持有数据，Rust 侧拥有公式库并负责判定。

以前 `atlas_runtime/data/summary_formulas.json` 只有 Python 的 `ir_fold` 读：
改了 `formula` 名或 `param` 端口，要等 `compute run` 运行时才炸，而公式库的
所有者（Rust）完全不知道有这张表。现在 `atlas formula verify-registry` 把这份
表编译期嵌入并核对「公式已分发 + 端口名与形参一致」；本测试从 Python 回归里
触发它，让两侧对同一份文件的解读也被对上（条目数一致）。

口径：核对结果由 Rust 给出，Python 不复述一遍判定、不另实现一份校验；
`atlas` 仍是唯一入口（PY-8）。
"""
from __future__ import annotations

import json
import os
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ATLAS_BIN = os.environ.get("ATLAS_BIN") or os.path.join(ROOT, "target", "debug", "atlas")


def test_python_fold_registry_is_verified_by_rust():
    if not os.path.exists(ATLAS_BIN):
        pytest.skip("需要 atlas 二进制；先 cargo build --bin atlas")
    proc = subprocess.run([ATLAS_BIN, "formula", "verify-registry", "--json"],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[:600]
    report = json.loads(proc.stdout)
    assert report["ok"], report["issues"]
    assert report["source"].endswith("summary_formulas.json"), report

    # 同一份文件，两侧读到的「有公式归属的条目数」必须一致：
    # Rust 侧按结构跳过说明文字与 identity 条目，Python 侧按同一结构计数。
    from atlas_runtime import data_tables

    counted = 0
    for section in ("folds", "online_folds"):
        entries = data_tables.entries("summary_formulas", section)
        counted += sum(1 for spec in entries.values()
                       if isinstance(spec, dict) and "formula" in spec)
    assert report["entries"] == counted, (
        "Python 归属表条目数与 Rust 核对数不一致：%s vs %s" % (counted, report["entries"]))
    assert counted > 0
