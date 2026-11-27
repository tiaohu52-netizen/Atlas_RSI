"""Authoritative runtime contracts.

The implementation is kept in :mod:`atlas_runtime.contract.core`; this package
preserves the historical ``atlas_runtime.contract`` import path.

`core` 里带 numpy（bundle 的值就是数组），而**生成契约表**
(`atlas_runtime.contract.generated`) 必须是纯 stdlib：协议层
（`atlas_runtime.channels.protocol`）只想要 schema id，不该被拖进重依赖。
所以这里用 PEP 562 惰性导出：只有真的取 `Bundle` / `Caliber` 这类符号时才加载 core
（PY-10 的惰性导入要求；也保证 `atlas … --help` 路径不炸）。
"""
import importlib


def _generated():
    return importlib.import_module(".generated", __name__)


def _core():
    return importlib.import_module(".core", __name__)


def __getattr__(name: str):
    # 这里不能用 `from . import core`：那会再次触发本函数（core 尚不是包属性），递归。
    # 也不在这里列名字表：直接看生成模块里有没有这个符号——生成器以后加名字也不用改这里。
    generated = vars(_generated())
    if name in generated and not name.startswith("__"):
        return generated[name]
    core = _core()
    if name == "__all__":
        return [key for key in vars(core) if not key.startswith("_")]
    try:
        return getattr(core, name)
    except AttributeError:
        raise AttributeError("atlas_runtime.contract 没有 %r" % name) from None


def __dir__():
    return sorted({*vars(_core()), *vars(_generated())})
