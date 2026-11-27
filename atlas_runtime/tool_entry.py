"""`atlas tool` 的唯一 Python 消费方。

Rust CLI 是统一入口，Python 工具只是被它拉起的**模块**：工具不解析 argv、
不持有 `__main__`、不各自装 argparse。工具清单位于唯一数据表，新增工具只改数据。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Sequence

from .py_discipline import _FILE

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def tools() -> dict:
    with _FILE.open(encoding="utf-8") as handle:
        return json.load(handle)["tables"]["tools"]["value"]


def run(name: str, argv: Sequence[str] | None = None) -> int:
    """按数据表加载一个工具模块并调用它的 `main(argv)`。"""
    table = tools()
    if name not in table:
        raise KeyError("没有登记工具 %r（现有：%s）" % (name, ", ".join(sorted(table))))
    row = table[name]
    path = ROOT.joinpath(row["path"])
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(row["module"], path)
    if spec is None or spec.loader is None:
        raise ImportError("无法加载工具模块 %s" % path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[row["module"]] = module
    spec.loader.exec_module(module)
    result = module.main(list(argv or []))
    if result is None:
        return 0
    return int(result)
