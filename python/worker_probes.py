"""探针族登记表、探针发现与探针注册表，以及机器可读的 component index。"""

from __future__ import annotations
import importlib
import inspect
import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from worker_protocol import MAX_ROW_ERRORS, OP_MODULE_PREFIX, adapt_stream_row, bundle_to_protocol, digest_json, emit, encode_value, error_line, load_op_module, now, operation_index, plain_bundle, schema_id, worker_ops, wire_value, worker_protocol_version
from worker_paths import _HERE

#: 探针族的登记表是**数据**（`python/worker_probe_groups.json`）：
#: 族名 ⇒ 该族包含的探针 `Probe.key`（每个探针类自己声明）。名字表写进 Python
#: 就是 PY-4/PY-5 违例（算子名单 + 模型内部名字面量）。
PROBE_GROUP_FILE = "worker_probe_groups.json"

#: 探针包：可寻址探针由**自己的声明**（``Probe.key``）进入注册表。
PROBE_PACKAGE = "atlas_runtime.probes"

PROBE_KEY_ATTRIBUTE = "key"

#: `Probe` 基类的默认 key 不是声明 ⇒ 没显式声明 key 的类不可寻址。
PROBE_UNDECLARED_KEY = "probe"

# --------------------------------------------------------------------------- 探针族（数据 + 声明）
def probe_group_table() -> Dict[str, List[str]]:
    """族名 ⇒ 该族包含的探针 key。登记表是数据；读不到就明说缺哪个文件。"""
    path = os.path.join(_HERE, PROBE_GROUP_FILE)
    if not os.path.isfile(path):
        raise ValueError("探针族登记表不存在：%s（PROTOCOL §1.1 的 `probe` 字段由它解释）" % path)
    with open(path, encoding="utf-8") as handle:
        table = json.load(handle)
    groups = table.get("groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("探针族登记表 %s 里没有非空的 `groups` 对象" % path)
    return {str(name): [str(key) for key in keys] for name, keys in groups.items()}

class _DeclaredProbeNames:
    """PROTOCOL §1.1 的探针族名，**首次访问时**才从数据文件读（导入无副作用，PY-10）。

    留这个只读视图是因为旧测试与 `worker_op_probe` 的报错文案要用 `probe_names`；
    它不复制名单：内容永远是那份数据文件。
    """

    __slots__ = ()

    def _names(self) -> List[str]:
        try:
            return sorted(probe_group_table())
        except Exception:
            return []

    def __iter__(self):
        return iter(self._names())

    def __len__(self) -> int:
        return len(self._names())

    def __getitem__(self, index: Any) -> Any:
        return self._names()[index]

    def __contains__(self, name: object) -> bool:
        return name in self._names()

#: 遗留名兼容：`worker.PROBE_NAMES` 仍是可迭代的族名视图。
PROBE_NAMES = _DeclaredProbeNames()

def discovered_probe_classes() -> Dict[str, Any]:
    """探针包里的**可寻址探针**：``{Probe.key: 类}``，名字由每个类自己声明（PY-5）。

    只认在该模块里定义的 ``Probe`` 子类；没有显式 key（还是基类默认值）的类不可寻址。
    两个类声明同一个 key ⇒ 说清楚冲突，不后写覆盖前写。
    """
    import pkgutil

    from atlas_runtime.probes import base as probe_base

    package = importlib.import_module(PROBE_PACKAGE)
    package_path = list(getattr(package, "__path__", None) or [])
    if not package_path:
        package_path = [os.path.abspath(os.path.join(_HERE, "..", "atlas_runtime", "probes"))]
    found: Dict[str, Any] = {}
    for info in pkgutil.iter_modules(package_path):
        if info.name == "base":
            continue
        module = importlib.import_module("%s.%s" % (PROBE_PACKAGE, info.name))
        for attribute in vars(module).values():
            if not inspect.isclass(attribute) or not issubclass(attribute, probe_base.Probe):
                continue
            if attribute.__module__ != module.__name__:
                continue          # 从别处导入的类归它自己的模块管
            key = str(getattr(attribute, PROBE_KEY_ATTRIBUTE, "") or "")
            if not key or key == PROBE_UNDECLARED_KEY:
                continue          # 没声明 key 的基类 / 混入不是可寻址探针
            if key in found and found[key] is not attribute:
                raise ValueError("探针 key %r 被 %s 和 %s 同时声明；同一口径不该有两个实现"
                                 % (key, found[key].__name__, attribute.__name__))
            found[key] = attribute
    return found

def _accepts_primitives(module: Any) -> bool:
    """op 模块是否声明自己执行 primitives（入口不写 op 名字链，PY-4）。"""
    return bool(getattr(module, "accepts_primitives", False))

def _call_op(module: Any, op: str, worker: Any, req: Dict[str, Any],
             emit_observation: Optional[Callable[[Dict[str, Any]], None]]) -> List[Dict[str, Any]]:
    """调用包提供的研究函数，或运行提供流式回执的 Worker 模块。"""
    if callable(module):
        value = module(worker, req)
        return [{"done": {"output": {"schema": getattr(module, "output_schema", "application/json"),
                                     "value": value}}}]
    handler = getattr(module, "op_%s" % op, None)
    if not callable(handler):
        raise ValueError("op 模块 %s 没有可调用的 op_%s(worker, req)" % (module.__name__, op))
    parameters = inspect.signature(handler).parameters
    if len(parameters) <= 1:
        return handler(worker)
    if emit_observation is not None and "emit_observation" in parameters:
        return handler(worker, req, emit_observation=emit_observation)
    return handler(worker, req)

def _probe_extra(req: Dict[str, Any]) -> Dict[str, Any]:
    """请求 ⇒ 探针的 batch.extra（口径参数从这里进来，不在探针里写死）。"""
    from atlas_runtime.worker_probe import probe_extra

    return probe_extra(req)

def _condition_cache(req: Dict[str, Any], device: str) -> Dict[str, Dict[str, Any]]:
    """请求 ⇒ 条件消融的批次表。"""
    from atlas_runtime.worker_probe import condition_cache

    return condition_cache(req, device)

def self_index() -> Dict[str, Any]:
    """遗留的机器可读 self-index（适配器 + operation + 执行器读数契约）。"""
    from atlas_runtime.adapters.registry import self_index as adapter_index
    from atlas_runtime.measure import REGISTRY

    # 信封与条目都用注册 kind `component_index`（与 `atlas component index` 同形状：
    # 契约必填 id）；Python 自造的 atlas.self_index/1 没有 Rust 契约，字段级校验整体落空。
    return {"schema": schema_id("component_index"), "id": "worker.self_index",
            "components": adapter_index() + operation_index() + REGISTRY.self_index()}
