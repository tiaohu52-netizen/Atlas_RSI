"""工具参数的唯一解析器：不再由每个脚本各自持有 argparse 入口。

参数声明在 `data/py_discipline.json` 的 `tool_specs` 里（数据，不是代码）。
解析失败就报错，不猜、不补默认值——默认值也来自声明。
"""
from __future__ import annotations

import builtins
import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

from .py_discipline import _FILE


def coerce(type_name: str, value: Any) -> Any:
    """类型名来自数据表；用反射取内建类型，不在代码里维护名字→类型名单。"""
    if type_name == "path":
        return Path(value)
    return getattr(builtins, type_name)(value)


@lru_cache(maxsize=1)
def _specs() -> dict:
    with _FILE.open(encoding="utf-8") as handle:
        return json.load(handle)["tables"]["tool_specs"]["value"]


def spec_for(tool: str) -> dict:
    if tool not in _specs():
        raise KeyError("工具 %r 没有在 tool_specs 里声明参数（不猜）" % tool)
    return _specs()[tool]


def parse(tool: str, argv: Sequence[str] | None = None) -> SimpleNamespace:
    spec = spec_for(tool)
    values: dict[str, Any] = {
        name.replace("-", "_"): (coerce(row["type"], row["default"])
                                  if row.get("default") is not None else None)
        for name, row in spec.items()
    }
    for name, row in spec.items():
        if row.get("flag"):
            values.setdefault(name.replace("-", "_"), False)

    tokens = list(argv or [])
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("--"):
            raise ValueError("工具 %r 不接受位置参数：%r" % (tool, token))
        raw = token[2:]
        name, _, inline = raw.partition("=")
        if name not in spec:
            raise KeyError("工具 %r 没有声明参数 --%s" % (tool, name))
        row = spec[name]
        key = name.replace("-", "_")
        if row.get("flag"):
            values[key] = True
            index += 1
            continue
        if not inline:
            index += 1
            if index >= len(tokens):
                raise ValueError("参数 --%s 后面缺值" % name)
            inline = tokens[index]
        values[key] = coerce(row.get("type", "str"), inline)
        index += 1
    for name, row in spec.items():
        if row.get("required") and values.get(name.replace("-", "_")) is None:
            raise ValueError("工具 %r 缺必需参数 --%s" % (tool, name))
    return SimpleNamespace(**values)
