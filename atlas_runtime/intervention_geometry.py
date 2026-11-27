"""atlas_runtime.intervention_geometry -- 从真实模块树提取干预几何。

这里只读结构（模块地址、Linear 宽度、head 属性），不做前向、不猜宽度。
缺失的字段保持 ``None``；Rust 侧解析器遇到缺失会明确报错。

**对象与角色从声明来，不从名字来**（设计 §2.5 / §3.2 PY-4 PY-5 / §5 阶段 4）：

* 哪个模块扮演注意力 / 前馈 = 模型自声明的 ``roles``
  （``atlas_runtime.declaration.declare``；它的角色判定消费 ``patterns/*.json`` 结构模式，
  是运行期唯一的角色权威）。本模块不再维护任何名字表，也没有带架构词的层号正则：
  声明里没有这两个角色 ⇒ 写进 ``meta.skipped``（缺什么、为什么），不按名字另起一套判断。
* 子模块槽位候选（哪个直接子模块占输出投影这个结构槽）、角色标签、产物字段名 =
  声明数据 ``atlas_runtime/data/intervention_geometry_slots.json``（经 ``data_tables`` 读取）；
  产物字段名与注册表契约逐一对账 —— 契约是唯一来源（来源 = ``atlas schema --all``）。
  新增家族或换一套命名 = 改那份数据，不改这里的代码。
* 层号 = 路径里最后一个纯数字段（只看形状不看词表，因此不需要任何家族名）。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from . import data_tables
from .contract.generated import SCHEMA_SHAPE, nested_shape, schema_id

SCHEMA_INTERVENTION_GEOMETRY = schema_id("intervention_geometry")

#: 角色声明、槽位候选与产物字段名的来源数据表（``atlas_runtime/data/<TABLE>.json``）。
TABLE = "intervention_geometry_slots"
KIND = "intervention_geometry"


class FieldDrift(RuntimeError):
    """声明数据给出的产物字段名不在注册表契约里：契约是唯一来源，数据只能引用它。"""


class MissingSlotValue(KeyError):
    """产物槽位没有取值：不把缺字段折成 None/0 塞进文档（PY-6 的同一条纪律）。"""


def _writer(definition: str):
    """返回 ``write(**slot_values) -> dict``：字段名来自声明数据并与契约对账。

    少给或多给槽位都抛错（声明里有的字段必须有值，声明里没有的不许出现）。
    """
    group = data_tables.entries(TABLE, "artifact_fields")[definition]
    fields = group["fields"]
    if group.get("contract_check"):
        target = str(group.get("contract_definition", ""))
        shape = nested_shape(KIND, target) if target else SCHEMA_SHAPE[KIND]
        declared = set(shape["properties"])
        unknown = sorted(set(fields.values()) - declared)
        if unknown:
            raise FieldDrift("声明数据 %s/%s 用了契约里没有的字段名 %s"
                             % (TABLE, definition, unknown))

    def write(**slot_values: Any) -> Dict[str, Any]:
        missing = sorted(set(fields) - set(slot_values))
        if missing:
            raise MissingSlotValue("%s 缺少槽位取值 %s" % (definition, missing))
        extra = sorted(set(slot_values) - set(fields))
        if extra:
            raise MissingSlotValue("%s 有多余槽位 %s（声明里没有）" % (definition, extra))
        return {fields[slot]: value for slot, value in slot_values.items()}

    return write


def _declaration(loaded: Any, model: Any) -> Dict[str, Any]:
    """这次提取用哪份**角色声明**：优先用加载器自带的 manifest，否则现场声明一次。"""
    manifest = getattr(loaded, "manifest", None) or {}
    if manifest.get("roles"):
        return manifest
    from .declaration import declare
    meta = getattr(loaded, "meta", None) or {}
    return declare(model, name=str(meta.get("name") or ""))


def _role_index(manifest: Dict[str, Any]) -> Dict[str, str]:
    """``模块地址 ⇒ 声明角色``；只有带 roles 的声明才进得来。"""
    roles: Dict[str, str] = {}
    for label, paths in (manifest.get("roles") or {}).items():
        for path in paths or []:
            roles[str(path)] = str(label)
    return roles


def _block_index(path: str) -> Optional[int]:
    """层号 = 路径里最后一个纯数字段（声明规则 ``last_numeric_path_segment``）。"""
    for part in reversed(str(path).split(".")):
        if part.isdigit():
            return int(part)
    return None


def _linear_dims(module: Any) -> Optional[Tuple[int, int]]:
    """(out_features, in_features) for Linear-like modules; None otherwise."""
    import torch.nn as nn

    if isinstance(module, nn.Linear):
        return int(module.out_features), int(module.in_features)
    weight = getattr(module, "weight", None)
    if weight is not None and getattr(weight, "ndim", 0) == 2:
        return int(weight.shape[0]), int(weight.shape[1])
    return None


def _output_projection(module: Any, candidates: List[str],
                       nested: Dict[str, str]) -> Optional[Tuple[str, Any, int, int]]:
    """在**直接子模块**里找占输出投影槽位的那一个（候选名来自声明数据，不是代码）。"""
    children = dict(module.named_children())
    for name in candidates:
        child = children.get(name)
        if child is None:
            continue
        dims = _linear_dims(child)
        if dims is not None:
            return name, child, dims[0], dims[1]
        # 容器型实现：子容器再嵌一层才是缩并；嵌法同样写在声明里。
        grand = dict(child.named_children()).get(nested["child"])
        if grand is not None:
            dims = _linear_dims(grand)
            if dims is not None:
                return "%s.%s" % (name, nested["child"]), grand, dims[0], dims[1]
    return None


def _attr_int(node: Any, names: List[str]) -> Optional[int]:
    for attr in names:
        value = getattr(node, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return None


def _head_geometry(module: Any, config: Any, manifest: Dict[str, Any],
                   output_width: Optional[int], caps: Dict[str, List[str]],
                   capability_keys: Dict[str, str]) -> Tuple[Optional[int], Optional[int],
                                                             Optional[int]]:
    """头数 / KV 头数 / 单头宽度：来自模块属性、config 或声明的能力清单；取不到 ⇒ None。"""
    heads = _attr_int(module, caps["heads_on_module"])
    kv_heads = _attr_int(module, caps["carry_on_module"])
    if heads is None:
        heads = _attr_int(config, caps["heads_on_config"])
    if kv_heads is None:
        kv_heads = _attr_int(config, caps["carry_on_config"])
    declared_caps = (manifest or {}).get("capabilities") or {}
    if heads is None and isinstance(declared_caps.get(capability_keys["heads"]), int):
        heads = int(declared_caps[capability_keys["heads"]])
    if kv_heads is None and isinstance(declared_caps.get(capability_keys["carry_heads"]), int):
        kv_heads = int(declared_caps[capability_keys["carry_heads"]])
    head_dim = getattr(module, "head_dim", None)
    if not isinstance(head_dim, int) or head_dim <= 0:
        head_dim = None
        if heads and output_width and output_width % heads == 0:
            head_dim = output_width // heads
    return heads, kv_heads, head_dim


def _module_last_width(module: Any) -> Optional[int]:
    width = None
    for child in module.modules():
        dims = _linear_dims(child)
        if dims is not None:
            width = dims[0]
    return width


def geometry(loaded: Any, spec: str = "") -> Dict[str, Any]:
    """提取 ``atlas.intervention_geometry/1``：角色用声明地址，槽位候选用声明数据。"""
    model = loaded.model
    roles = data_tables.entries(TABLE, "roles")
    child_slots = data_tables.entries(TABLE, "child_slots")
    nested = data_tables.entries(TABLE, "nested_output")
    head_attrs = data_tables.entries(TABLE, "head_attrs")
    capability_keys = data_tables.entries(TABLE, "capability_keys")
    ffn_field = data_tables.field(TABLE, "artifact_fields", "layer", "fields")["ffn"]
    write_document = _writer("document")
    write_layer = _writer("layer")
    write_attention = _writer("attention")
    write_module = _writer("module")
    write_meta = _writer("meta")

    meta = getattr(loaded, "meta", None) or {}
    config = getattr(model, "config", None)
    name = str(meta.get("name") or spec or "model")
    manifest = _declaration(loaded, model)
    role_of_path = _role_index(manifest)
    modules_by_path = dict(model.named_modules())
    layers: Dict[int, Dict[str, Any]] = {}
    modules: Dict[str, Dict[str, Any]] = {}
    skipped: List[str] = []

    def add_module(path: str, role: Optional[str], width: Optional[int]) -> None:
        if not path:
            return
        modules.setdefault(
            path, write_module(id=path, path=path, role=role, width=width))

    def block_of(path: str) -> str:
        return path.rsplit(".", 1)[0] if "." in path else path

    def declared_paths(role_slot: str) -> List[str]:
        return sorted(path for path, label in role_of_path.items() if label == roles[role_slot])

    def check_addresses(paths: List[str], role_slot: str) -> None:
        for path in paths:
            if path not in modules_by_path:
                skipped.append("%s: 声明角色 %s 给出的地址不在模块树里" % (path, roles[role_slot]))

    attention_paths = declared_paths("attention")
    ffn_paths = declared_paths("ffn")
    if not attention_paths and not ffn_paths:
        skipped.append("role_source: 声明里没有注意力/前馈角色 ⇒ 几何按缺失处理，不按名字猜")
    check_addresses(attention_paths, "attention")
    check_addresses(ffn_paths, "ffn")

    for path in attention_paths:
        module = modules_by_path.get(path)
        if module is None:
            continue
        projection = _output_projection(module, child_slots["output_candidates"], nested)
        if projection is None:
            skipped.append("%s: attention without a recognizable output projection" % path)
            continue
        index = _block_index(path)
        if index is None:
            skipped.append("%s: attention without a parseable layer index" % path)
            continue
        out_name, _out_module, out_features, in_features = projection
        heads, kv_heads, head_dim = _head_geometry(
            module, config, manifest, in_features, head_attrs, capability_keys)
        entry = layers.setdefault(index, write_layer(
            attention=None, index=index, ffn=None, path=block_of(path), width=out_features))
        if entry["attention"] is None:
            entry["attention"] = write_attention(
                head_dim=head_dim, input_width=out_features, module=path,
                heads=heads, carry_heads=kv_heads,
                output_projection=("%s.%s" % (path, out_name)) if out_name else None,
                output_width=in_features)
            add_module(path, roles["attention"], out_features)
            if out_name:
                add_module("%s.%s" % (path, out_name), roles["attention_output"], out_features)
            add_module(block_of(path), roles["block"], out_features)
        else:
            skipped.append("%s: duplicate attention candidate for layer %s" % (path, index))

    for path in ffn_paths:
        module = modules_by_path.get(path)
        if module is None:
            continue
        index = _block_index(path)
        if index is None:
            skipped.append("%s: 前馈角色不在任何层里（地址里没有数字段）" % path)
            continue
        width = _module_last_width(module)
        if width is None:
            skipped.append("%s: 前馈角色没有可读的二维权重宽度" % path)
            continue
        entry = layers.setdefault(index, write_layer(
            attention=None, index=index, ffn=None, path=block_of(path), width=None))
        if entry[ffn_field] is None:
            entry[ffn_field] = write_module(id=path, path=path, role=roles["ffn"], width=width)
            add_module(path, roles["ffn"], width)

    # 层地址本身就是可干预的模块目标，即使这一层没有注意力/前馈命中。
    for layer in layers.values():
        add_module(layer["path"], roles["block"], layer["width"])

    return write_document(
        layers=[layers[index] for index in sorted(layers)],
        meta=write_meta(
            adapter=meta.get("adapter"), device=meta.get("device"),
            extractor="atlas_runtime.intervention_geometry",
            block_count=len(layers), skipped=skipped, spec=spec,
            role_source="%s.%s" % (data_tables.entries(TABLE, "role_source")["module"],
                                   data_tables.entries(TABLE, "role_source")["function"])),
        model=name,
        modules=[modules[key] for key in sorted(modules)],
        schema=SCHEMA_INTERVENTION_GEOMETRY)


def write_geometry(doc: Dict[str, Any], out: str) -> str:
    import json
    import os

    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "intervention_geometry.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, ensure_ascii=False, indent=1)
    return path

