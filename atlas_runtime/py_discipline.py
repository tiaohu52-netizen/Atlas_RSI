"""PY 纪律里「名单 / 模式 / 契约 id」的唯一数据出口。

代码里不再写模型内部名字、识别用正则、数值默认值或工具契约 id 的字面量：
它们都在 `data/py_discipline.json` 里声明，按 key 取。新增能力只改数据文件。
惰性读取，导入期不碰磁盘。
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

_FILE = Path(__file__).with_name("data").joinpath("py_discipline.json")


@lru_cache(maxsize=1)
def _tables() -> dict:
    with _FILE.open(encoding="utf-8") as handle:
        return json.load(handle)["tables"]


def _value(table: str, key: str) -> Any:
    declared = _tables()[table]
    if key not in declared["value"]:
        raise KeyError("py_discipline.json 缺 %s.%s（不猜、不兜底）" % (table, key))
    return declared["value"][key]


def recognition(key: str) -> str:
    """按名字识别模型结构时使用的名字/正则，只从数据表取。"""
    return str(_value("recognition_names", key))


def default(key: str) -> Any:
    """配置里显式的默认参数，只从数据表取；缺失仍由调用方具名处理。"""
    return _value("numeric_defaults", key)


def tool_schema_id(key: str) -> str:
    """工具/探针对照的契约 id，只从数据表取，不在脚本里手写。"""
    return str(_value("tool_schema_ids", key))


def declared(key: str):
    """模块级名单/常量只从数据表取；改数据不改代码。"""
    return _value("declared_constants", key)
