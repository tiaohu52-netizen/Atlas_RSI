"""export_flow_archify.py —— IR 生产者：把 atlas.plan/1 + run_receipt.json 导出为 Archify architecture JSON。

不依赖 Node；输出可在装有 Node 的机器上用 Archify CLI 离线渲染。

**本模块是 IR 生产者**（设计 §3.1 / §3.2 PY-8）：把模型或已有产物转成 IR / 展示文档，位置在核心之外、与人类用户同级 —— 只能通过写 IR、调用 ``atlas`` 与 Atlas 交互；生产者自己不持有第二入口：不解析 argv、没有 argparse。
调用形态：``main(ExportFlowArchifyArgs(...)) -> int``。
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from atlas_runtime.flow_archify import export


def default_archify_root() -> Path:
    """Archify 检出目录的默认值。

    ``paths.py`` 不覆盖它（它在核心之外，也不是模型工件/行集），所以**不猜**：
    只认 ``ATLAS_ARCHIFY_ROOT``，未设置就明确报错，不回落任何历史路径。
    """
    raw = os.environ.get("ATLAS_ARCHIFY_ROOT")
    if not raw:
        raise RuntimeError(
            "缺少 Archify 检出目录：paths.py 没有它的解析器，本机也没有可猜的默认值；"
            "请设置 ATLAS_ARCHIFY_ROOT，或给 ExportFlowArchifyArgs.archify_root 显式传值。")
    return Path(raw).expanduser()



@dataclass(frozen=True)
class ExportFlowArchifyArgs:
    """atlas.plan/1 + run_receipt.json ⇒ Archify architecture JSON（IR 片段）。"""
    plan: Path
    receipt: Path
    out: Path
    archify_root: Path
    output_html: Optional[str] = None
    title: Optional[str] = None


def main(a: ExportFlowArchifyArgs) -> int:

    try:
        doc = export(
            Path(a.plan), Path(a.receipt), Path(a.out),
            Path(a.archify_root), a.output_html, a.title,
        )
    except Exception as exc:
        print("[error] %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 2
    print("[ok] %s · %d components · %d connections" % (
        a.out, len(doc["components"]), len(doc["connections"])))
    return 0
