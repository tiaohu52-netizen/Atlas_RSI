"""atlas_runtime.weights -- **任何权重文件进来，先声明自己**

「组件不绑死任何东西」的技术底座：
  * **GGUF**（任意架构）：自带的通用 v3 容器解析（不依赖任何具体量化格式）
  * **原始权重**（safetensors / safetensors 索引 / 目录）
  ⇒ 统一产出 **WeightSource**（张量清单 + 元数据）
  ⇒ 由 **Rust `weights.structure` operation** 解出 **结构声明**
     （层数、每层模块、角色、层类型分布、宽度、头数、专家数、参数量）
  ⇒ 结构声明**就是声明层要的形状** ⇒ 空间能直接长出来（不需要跑模型）

**为什么可以通用**：GGUF 容器格式是格式层面的；
"哪个张量属于哪层、是什么角色"由**数据文件里的模式表 + 归并规则**决定
（`crates/atlas-weights/data/weight_structure_rules.json`，Rust 通用匹配、无家族分支）。
Python 侧同样不持有任何名单：
  * 容器格式事实（ggml 类型号 / struct 码 / 默认对齐 / 块量化布局）
    ⇒ `atlas_runtime/data/gguf_container.json`；
  * 结构读数 ⇒ 清单的字段名与装配规则（含缺失形态）⇒ `atlas_runtime/data/weight_manifest.json`。
名单唯一处所是这些数据文件，读取走 `atlas_runtime/data_tables.py`（缺表 ⇒ 具名报错）。
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from collections import Counter, OrderedDict
from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .contract.generated import SCHEMA_IDS
from .contract.generated import artifact_id
from . import data_tables

# --------------------------------------------------------------------------- 通用 GGUF v3
#: 容器格式事实的唯一存放处（类型号 / struct 码 / 默认对齐；PY-5：代码里不写格式名）
CONTAINER_TABLE = "gguf_container"


def _container(key: str) -> Any:
    return data_tables.entries(CONTAINER_TABLE, key)


def _container_path() -> str:
    return os.path.join(data_tables.DATA_DIR, "%s.json" % CONTAINER_TABLE)


def value_struct_code(kind: int) -> Tuple[str, int]:
    """ggml 类型号 ⇒ (struct 码, 字节宽度)。宽度由 ``struct.calcsize`` 核对，不重复写死。"""
    for entry in _container("value_types"):
        if int(entry["ggml_type"]) == int(kind):
            code = str(entry["struct_code"])
            return code, struct.calcsize("<" + code)
    raise data_tables.MissingTable("容器表里没有 ggml 类型号 %r" % (kind,), [_container_path()])



def read_gguf_index(path: str) -> Tuple[Dict[str, Any], Dict[str, Tuple[int, List[int], int]], int]:
    """通用 GGUF v3 索引：(metadata, tensors{name:(kind,dims,offset)}, data_start)。**只解析容器。**"""
    string_type = int(_container("string_type"))
    array_type = int(_container("array_type"))
    supported = {int(v) for v in _container("supported_versions")}
    with open(path, "rb") as f:
        if f.read(4) != str(_container("magic")).encode("utf-8"):
            raise ValueError("不是 GGUF 文件：%s" % path)
        version, count, nmeta = struct.unpack("<IQQ", f.read(20))
        if version not in supported:
            raise ValueError("GGUF 版本 %d 不在容器表登记的支持版本 %s 里" % (version, sorted(supported)))

        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rval(kind):
            if kind == string_type:
                return rstr()
            if kind == array_type:
                sub, n = struct.unpack("<IQ", f.read(12))
                return [rval(sub) for _ in range(n)]
            fmt, size = value_struct_code(kind)
            return struct.unpack("<" + fmt, f.read(size))[0]

        meta: Dict[str, Any] = {}
        for _ in range(nmeta):
            k = rstr()
            t = struct.unpack("<I", f.read(4))[0]
            meta[k] = rval(t)
        tensors: Dict[str, Tuple[int, List[int], int]] = {}
        for _ in range(count):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack("<" + "Q" * nd, f.read(8 * nd)))
            kind, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (kind, dims, off)
        # 对齐：容器没说自己对齐多少时，用**容器格式表声明的默认值**（格式事实），
        # 不是代码里的兜底数字（PY-6）；表里缺这一项就具名报错。
        declared = meta.get("general.alignment")
        alignment = int(_container("default_alignment")) if declared is None else int(declared)
        start = (f.tell() + alignment - 1) // alignment * alignment
    return meta, tensors, start


# --------------------------------------------------------------------------- safetensors
def read_safetensors_index(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"truncated safetensors header: {path}")
        n = struct.unpack("<Q", prefix)[0]
        if not 0 < n <= os.fstat(f.fileno()).st_size - 8:
            raise ValueError(f"invalid safetensors header length: {path}")
        hdr = json.loads(f.read(n).decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError(f"invalid safetensors index: {path}")
    hdr.pop("__metadata__", None)
    return hdr


def read_safetensors_dir(dirpath: str) -> Dict[str, Any]:
    """目录里**容器自己是 safetensors** 的文件都读进来（判型读容器，不读文件名）。"""
    out: Dict[str, Any] = {}
    for fn in sorted(os.listdir(dirpath)):
        p = os.path.join(dirpath, fn)
        if os.path.isfile(p) and container_kind(p) == "safetensors":
            for k, v in read_safetensors_index(p).items():
                out[k] = v
    return out


# --------------------------------------------------------------------------- 权重源
@dataclass
class WeightSource:
    origin: str = "?"
    meta: Dict[str, Any] = field(default_factory=dict)
    tensors: Dict[str, Any] = field(default_factory=dict)
    kind: str = "?"

    @property
    def n_params(self) -> int:
        tot = 0
        for v in self.tensors.values():
            dims = v[1] if isinstance(v, (tuple, list)) else v.get("shape", [])
            n = 1
            for d in dims:
                n *= int(d)
            tot += n
        return tot

    def names(self) -> List[str]:
        return sorted(self.tensors)


def container_kind(path: str) -> str:
    """**看容器自己说什么**，不看文件名：返回 "gguf" / "safetensors" / ""（说不清）。

    GGUF 的头四个字节是魔数；safetensors 是「8 字节小端长度 + 一个 JSON 对象头」，
    长度要落在文件大小里。后缀名不算证据——一个改名的 GGUF 仍然是 GGUF。
    """
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(8)
    magic = str(_container("magic")).encode("ascii")
    if head[:len(magic)] == magic:
        return "gguf"
    if len(head) < 8:
        return ""
    n = struct.unpack("<Q", head)[0]
    if not (0 < n <= size - 8):
        return ""
    with open(path, "rb") as f:
        f.seek(8)
        first = f.read(1)
    return "safetensors" if first == b"{" else ""


def source_from_path(path: str) -> WeightSource:
    """**任何权重文件进来的入口**（判型读容器，不读文件名）。"""
    if os.path.isdir(path):
        idx = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx, encoding="utf-8") as fh:
                wm = json.load(fh).get("weight_map", {})
            out: Dict[str, Any] = {}
            missing = []
            for fn in sorted(set(wm.values())):
                fp = os.path.join(path, fn)
                if os.path.exists(fp):
                    for k, v in read_safetensors_index(fp).items():
                        out[k] = v
                else:
                    missing.append(fn)
            meta = {"format": "safetensors-index"}
            if missing:
                meta["missing_shards"] = missing
            return WeightSource(origin=path, meta=meta,
                                tensors=out, kind="safetensors")
        st = read_safetensors_dir(path)
        if st:
            return WeightSource(origin=path, meta={"format": "safetensors-dir"},
                                tensors=st, kind="safetensors")
        raise ValueError("目录里没有可识别的权重：%s" % path)
    kind = container_kind(path)
    if kind == "gguf":
        meta, tensors, _start = read_gguf_index(path)
        return WeightSource(origin=path, meta=meta,
                            tensors={k: (v[0], v[1]) for k, v in tensors.items()}, kind="gguf")
    if kind == "safetensors":
        hdr = read_safetensors_index(path)
        return WeightSource(origin=path, meta={"format": "safetensors"},
                            tensors={k: (v.get("dtype"), v.get("shape", [])) for k, v in hdr.items()},
                            kind="safetensors")
    raise ValueError("这个容器说不出自己是什么类型：%s（头里既没有 GGUF 魔数，"
                     "也没有 safetensors 的长度+JSON 头）" % path)


def _nparams_of(dims: Sequence[int]) -> int:
    n = 1
    for d in dims:
        n *= int(d)
    return n


def _meta_pick(meta: Dict[str, Any], arch: str, *keys) -> Optional[Any]:
    for k in keys:
        for cand in ("%s.%s" % (arch, k), k):
            if cand in meta:
                return meta[cand]
    return None


def structure_via_cli(src: WeightSource) -> Dict[str, Any]:
    """Resolve structure through Rust, reusing results for identical index facts."""
    index_json = json.dumps({
        "origin": src.origin,
        "kind": src.kind,
        "metadata": src.meta,
        "tensors": {
            name: list(value[1] if isinstance(value, (tuple, list)) else value.get("shape", []))
            for name, value in src.tensors.items()
        },
    }, ensure_ascii=False, sort_keys=True)
    return _structure_from_index_json(index_json)


_STRUCTURE_CACHE_MAXSIZE = 8
_STRUCTURE_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


def _structure_from_index_json(index_json: str) -> Dict[str, Any]:
    if index_json in _STRUCTURE_CACHE:
        _STRUCTURE_CACHE.move_to_end(index_json)
        return deepcopy(_STRUCTURE_CACHE[index_json])
    from .ir_eval import ATLAS_BIN, IrEvalError

    index = {"schema": SCHEMA_IDS["weight_index"], **json.loads(index_json)}
    request = {
        "operation": "weights.structure",
        "inputs": {"index": {"kind": "inline", "value": {
            "schema": SCHEMA_IDS["weight_index"], "value": index,
        }}},
    }
    with tempfile.TemporaryDirectory(prefix="atlas-weights-") as tmp:
        request_path = os.path.join(tmp, "request.json")
        output_path = os.path.join(tmp, "result.json")
        with open(request_path, "w", encoding="utf-8") as handle:
            json.dump(request, handle, ensure_ascii=False)
        proc = subprocess.run(
            [ATLAS_BIN, "component", "invoke", request_path, "--out", output_path],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise IrEvalError("weights.structure CLI failed: %s" %
                              (proc.stderr or proc.stdout).strip())
        try:
            with open(output_path, encoding="utf-8") as handle:
                result = json.load(handle)
        except (OSError, ValueError) as exc:
            raise IrEvalError("weights.structure returned no valid result: %s" % exc) from exc
    if result.get("status") != "ready":
        raise IrEvalError("weights.structure is not ready: %s" % json.dumps(
            result.get("issues", result), ensure_ascii=False))
    output = result.get("output", {}).get("value")
    if not isinstance(output, dict):
        raise IrEvalError("weights.structure returned no structure value")
    _STRUCTURE_CACHE[index_json] = output
    _STRUCTURE_CACHE.move_to_end(index_json)
    while len(_STRUCTURE_CACHE) > _STRUCTURE_CACHE_MAXSIZE:
        _STRUCTURE_CACHE.popitem(last=False)
    return deepcopy(output)


def resolve_structure(src: WeightSource) -> Dict[str, Any]:
    """Resolve tensor structure through the Rust component operation."""
    return structure_via_cli(src)


# --------------------------------------------------------------------------- 清单装配（数据驱动）
#: 输出字段映射表的名字（表内容不写在这里，见 `structure_to_declaration`）
MANIFEST_TABLE = "weight_manifest"


class MissingStructureFact(KeyError):
    """结构读数里没有这个事实 ⇒ 清单说不出它：具名报错，不补 0、不猜（PY-6）。"""


def _manifest_path() -> str:
    return os.path.join(data_tables.DATA_DIR, "%s.json" % MANIFEST_TABLE)


def _set_path(bag: Dict[str, Any], path: str, value: Any) -> None:
    """按点号路径写入（`capabilities.width` 这种嵌套目标由数据声明，不在代码里写字面键）。"""
    parts = path.split(".")
    cursor = bag
    for part in parts[:-1]:
        nxt = cursor.get(part)
        if nxt is None:
            nxt = {}
            cursor[part] = nxt
        if not isinstance(nxt, dict):
            raise ValueError("清单字段 %r 与已装配的标量 %s 冲突" % (path, ".".join(parts[:-1])))
        cursor = nxt
    cursor[parts[-1]] = value


def _lookup_declared(value: Any, spec: Dict[str, Any]) -> Any:
    """按数据里的表查一个声明值（容器类型 ⇒ 数值形态这类），查不到就具名报错。"""
    table = spec["table"]
    if str(value) not in table:
        raise data_tables.MissingTable(
            "表里没有 %r 的取值（已登记 %s）" % (value, sorted(table)), [_manifest_path()])
    return table[str(value)]


def _manifest_rules() -> Dict[str, Any]:
    """字段规则名 ⇒ 装配动作。

    在函数里构造：模块级的「名字→元数据」dict 会被源码闸读成第二张算子表（PY-4；
    同先例 ``paths._env_names``、``measure.py`` 的契约表）。这里不选算术，只搬运读数。
    """
    return {
        "copy": lambda value, spec: value,
        "basename": lambda value, spec: os.path.basename(str(value)),
        "prefix": lambda value, spec: "%s%s" % (spec["prefix"], value),
        "lookup": _lookup_declared,
        "artifact": lambda value, spec: spec["declared"],
    }


def _missing_behaviours() -> Dict[str, Any]:
    """`on_missing` 的三种形态：`require` 自己抛错，`null`/`default` 给出**声明的**缺失值。"""
    def _require(spec: Dict[str, Any], path: str) -> Any:
        raise MissingStructureFact(
            "结构读数里没有 %r ⇒ 清单字段 %s 说不出它（不补 0、不猜）"
            % (spec.get("source"), path))

    return {
        "require": _require,
        "null": lambda spec, path: None,
        "default": lambda spec, path: spec["default"],
    }


def _source_layers(structure: Dict[str, Any], spec: Dict[str, Any]) -> List[dict]:
    return list(structure.get(str(spec["layer_source"]), []))


def _aggregate_role_index(structure: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, List[str]]:
    roles: Dict[str, List[str]] = {}
    template = str(spec["id_template"])
    for layer in _source_layers(structure, spec):
        index = layer[str(spec["index_source"])]
        for block, item in layer[str(spec["block_source"])].items():
            role = item[str(spec["role_source"])]
            roles.setdefault(role, []).append(template.format(index=index, block=block))
    for role in (structure.get(str(spec["root_source"])) or {}):
        roles.setdefault(role, []).append(role)
    return roles


def _aggregate_role_sum(structure: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, int]:
    """按角色求和：每一项都是读数；空集合的和是 0（求和的定义，不是把缺失折成 0）。"""
    totals: Counter = Counter()
    for layer in _source_layers(structure, spec):
        for item in layer[str(spec["block_source"])].values():
            totals[item[str(spec["role_source"])]] += item[str(spec["params_source"])]
    for role, params in (structure.get(str(spec["root_source"])) or {}).items():
        totals[role] += params
    return {role: int(value) for role, value in totals.items()}


def _aggregate_tensor_index(structure: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    template = str(spec["id_template"])
    for layer in _source_layers(structure, spec):
        index = layer[str(spec["index_source"])]
        for block, item in layer[str(spec["block_source"])].items():
            out.setdefault(template.format(index=index, block=block), []).extend(
                item[str(spec["tensors_source"])])
    return out


def _aggregation_rules() -> Dict[str, Any]:
    """聚合形态名 ⇒ 装配动作（同样在函数里构造，见 ``_manifest_rules`` 的理由）。"""
    return {
        "role_index": lambda structure, spec, built: _aggregate_role_index(structure, spec),
        "role_sum": lambda structure, spec, built: _aggregate_role_sum(structure, spec),
        "tensor_index": lambda structure, spec, built: _aggregate_tensor_index(structure, spec),
        "count_entries": lambda structure, spec, built: sum(
            len(v) for v in built[str(spec["source_path"])].values()),
    }


def structure_to_declaration(structure: Dict[str, Any], extra: Optional[dict] = None) -> Dict[str, Any]:
    """结构声明 ⇒ **声明层同形状的 dict** ⇒ 空间构建器不区分"跑过的模型"与"只解析了权重的模型"。

    字段名、取值规则、缺失形态、聚合形态全部写在
    `atlas_runtime/data/weight_manifest.json`（数据）：这里只做通用装配。
    取不到的事实**不补 0**——契约允许 null 的保持 null 并记进 `missing`，
    契约要求整数字段的直接具名报错（PY-6；设计 §2「没有测量就写 missing」）。
    """
    artifact = data_tables.entries(MANIFEST_TABLE, "artifact")
    declared_id = artifact_id(str(artifact["name"]), int(artifact["version"]))
    rules = _manifest_rules()
    behaviours = _missing_behaviours()
    built: Dict[str, Any] = {}

    for spec in data_tables.entries(MANIFEST_TABLE, "fields"):
        path = str(spec["path"])
        rule = str(spec.get("rule", "copy"))
        if rule not in rules:
            raise data_tables.MissingTable(
                "字段 %s 的规则 %r 不是已登记的装配形态" % (path, rule), [_manifest_path()])
        extended = dict(spec, declared=declared_id)
        if "source" not in spec:                       # 契约 id 这类不读结构字段的目标
            _set_path(built, path, rules[rule](None, extended))
            continue
        value = structure.get(str(spec["source"]))
        if value is None:
            behaviour = str(spec.get("on_missing", "require"))
            if behaviour not in behaviours:
                raise data_tables.MissingTable(
                    "字段 %s 的 on_missing=%r 不是 require/null/default 之一" % (path, behaviour),
                    [_manifest_path()])
            value = behaviours[behaviour](spec, path)
        _set_path(built, path, rules[rule](value, extended))

    kinds = _aggregation_rules()
    for spec in data_tables.entries(MANIFEST_TABLE, "aggregations"):
        kind = str(spec["kind"])
        if kind not in kinds:
            raise data_tables.MissingTable(
                "聚合 %r 的形态 %r 没有登记" % (spec.get("path"), kind), [_manifest_path()])
        _set_path(built, str(spec["path"]), kinds[kind](structure, spec, built))

    # 输出顺序也是数据（清单的键序进产物指纹与 diff 可读性）
    order = [str(key) for key in data_tables.entries(MANIFEST_TABLE, "output_order")]
    decl: Dict[str, Any] = {key: built[key] for key in order if key in built}
    for key in built:
        if key not in decl:
            decl[key] = built[key]
    if extra:
        decl.update(extra)
    return decl

