"""Load and cache model naming patterns, dispatch tables, and other declared runtime data.

Missing files or entries are reported with MissingTable."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict, List, Mapping

__all__ = ["DATA_DIR", "MissingTable", "table", "entries", "field", "names",
           "ref", "TableRef", "reset_cache"]

#: 数据目录（可用 ``ATLAS_DATA_TABLES`` 覆盖，与 ``paths.py`` 同一纪律：不写死绝对路径）。
DATA_DIR = os.environ.get("ATLAS_DATA_TABLES") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data")


class MissingTable(KeyError):
    """词表文件或其中的一个键不在：带上查过的位置，让「缺数据」看得见。"""

    def __init__(self, what: str, looked: List[str]):
        self.what = what
        self.looked = list(looked)
        super().__init__("数据表缺少 %s；查过：%s" % (what, "、".join(self.looked) or "(无)"))


@lru_cache(maxsize=None)
def _load(name: str) -> Mapping[str, Any]:
    """读一份词表（按名字缓存；导入期不碰磁盘 —— PY-10「模块导入无副作用」）。"""
    path = os.path.join(DATA_DIR, "%s.json" % name)
    if not os.path.isfile(path):
        raise MissingTable("%s.json" % name, [path])
    with open(path, encoding="utf-8") as handle:
        doc = json.load(handle)
    if not isinstance(doc, dict):
        raise MissingTable("%s.json 的顶层不是对象" % name, [path])
    provenance = str(doc.get("source", ""))
    if not provenance:
        raise MissingTable("%s.json 缺少 source（谁给的这份词表）" % name, [path])
    return doc


def table(name: str) -> Mapping[str, Any]:
    """整份词表（只读）。"""
    return _load(name)


def entries(name: str, key: str) -> Any:
    """词表里的一个键；没有就抛 :class:`MissingTable`（不返回空 dict/list）。"""
    doc = _load(name)
    if key not in doc:
        raise MissingTable("%s.json 的 %r" % (name, key), [os.path.join(DATA_DIR, "%s.json" % name)])
    return doc[key]


def field(name: str, key: str, item: str, subkey: str) -> Any:
    """``表 → 键 → 条目 → 子字段`` 四段取值；任何一段缺失都抛 :class:`MissingTable`。"""
    bag = entries(name, key)
    if not isinstance(bag, dict) or item not in bag:
        raise MissingTable("%s.json 的 %s[%r]" % (name, key, item),
                           [os.path.join(DATA_DIR, "%s.json" % name)])
    row = bag[item]
    if not isinstance(row, dict) or subkey not in row:
        raise MissingTable("%s.json 的 %s[%r].%s" % (name, key, item, subkey),
                           [os.path.join(DATA_DIR, "%s.json" % name)])
    return row[subkey]


def names(name: str, key: str) -> List[str]:
    """一个列表键的元素（顺序照数据给）。"""
    bag = entries(name, key)
    if not isinstance(bag, list):
        raise MissingTable("%s.json 的 %r 不是数组" % (name, key),
                           [os.path.join(DATA_DIR, "%s.json" % name)])
    return [str(item) for item in bag]


class TableRef:
    """模块级可持有的**惰性词表引用**：名单在数据文件里，首次使用才读盘。

    PY-4 要求名单不由代码持有；S3 又要求模块导入期不做 IO。两者用这个代理同时满足：
    赋值只构造引用，``__iter__`` / ``in`` / ``[]`` / 属性委托到真实容器时才
    :meth:`entries` 读数据。缺表或键缺失 ⇒ :class:`MissingTable`，不返回空表。
    """

    __slots__ = ("_name", "_key", "_kind")

    def __init__(self, name: str, key: str, kind: str = "tuple"):
        self._name, self._key, self._kind = name, key, kind

    @property
    def value(self):
        bag = entries(self._name, "tables")
        if not isinstance(bag, dict) or self._key not in bag:
            raise MissingTable("%s.json 的 tables[%r]" % (self._name, self._key),
                               [os.path.join(DATA_DIR, "%s.json" % self._name)])
        raw = bag[self._key]["value"]
        return {"tuple": tuple, "list": list, "set": set, "dict": dict}[self._kind](raw)

    def __iter__(self):
        return iter(self.value)

    def __contains__(self, item):
        return item in self.value

    def __getitem__(self, item):
        return self.value[item]

    def __len__(self):
        return len(self.value)

    def __bool__(self):
        return bool(self.value)

    def __eq__(self, other):
        return self.value == other

    def __hash__(self):
        return hash(self.value)

    def __add__(self, other):
        return self.value + other

    def __radd__(self, other):
        return other + self.value

    def __repr__(self):
        return "TableRef(%s.%s) => %r" % (self._name, self._key, self.value)

    def __getattr__(self, item):
        # tuple.index/count、dict.get/keys/items 等容器方法按需委托
        return getattr(self.value, item)


def ref(name: str, key: str, kind: str = "tuple") -> TableRef:
    """取一份惰性词表引用（模块级常量用，不在导入期读盘）。"""
    return TableRef(name, key, kind)


def reset_cache() -> None:
    """清掉缓存（测试换 ``ATLAS_DATA_TABLES`` 后用）。"""
    _load.cache_clear()
