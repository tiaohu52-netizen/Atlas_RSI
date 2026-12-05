"""atlas_runtime.hf_quant -- **HF 4-bit（bitsandbytes nf4/fp4）权重的原生解码**

为什么要有它
------------
HF 的 4-bit 检查点里装的是**块量化后的数字**（块量化 + 每块一个标量），
数学上完全可解——把它解开**不需要 bitsandbytes，也不需要 accelerate**。
以前这条路被一个**可选依赖**挡死：装不上 accelerate 时，Atlas 把第三方
ImportError 原样当自己的状态交出去（契约 §1.2(a)）。

本模块的口径
------------
* **布局事实**在 atlas_runtime/data/hf_quant_layout.json；每条事实的出处与
  验证状态写在同一条的 verification 字段里。
* **码本 / 块长 / 形状优先取工件自带的 quant_state**；工件没带才用表里的兜底。

本模块只解**数字**：不替家族选架构、不改前向语义、不改装载口径。
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from . import data_tables
from .adapters.base import IngestRefusal, MissingEdge, UndeterminedArtifact

_TABLE = "hf_quant_layout"


# --------------------------------------------------------------------- 布局表
def layout() -> Dict[str, Any]:
    """整份布局表（只读）。"""
    return dict(data_tables.table(_TABLE))


def _section(name: str) -> Dict[str, Any]:
    value = data_tables.entries(_TABLE, name)
    if not isinstance(value, dict):
        raise ValueError("%s.json 的 %r 不是对象" % (_TABLE, name))
    return dict(value)


def packing() -> Dict[str, Any]:
    """打包口径（块长 / nibble 顺序 / 块序 / 嵌套索引）。"""
    return _section("packing")


def codebook_for(quant_type: str) -> List[float]:
    """某个量化类型的码本。

    码本**不是猜的**：优先用工件自带的 quant_state；工件没带才用布局表里的兜底，
    而表里的兜底在 verification 里写明了它的出处与验证状态。
    """
    types = _section("quant_types")
    entry = types.get(str(quant_type))
    if entry is None:
        raise UnsupportedQuantization(
            "布局表里没有量化类型 %r（已登记: %s）" % (quant_type, ", ".join(sorted(types))))
    if not entry.get("native_decode"):
        raise UnsupportedQuantization(
            "量化类型 %r 本机不做原生解码：%s"
            % (quant_type, entry.get("verification") or "布局表未登记原生解码口径"))
    values = list(entry.get("codebook") or [])
    if not values:
        raise UnsupportedQuantization("量化类型 %r 的码本是空的（布局表未登记）" % quant_type)
    return [float(v) for v in values]


# --------------------------------------------------------------------- 识别
def detect_4bit(config: Any) -> Optional[Dict[str, Any]]:
    """这个 config 声明的是不是 bitsandbytes 4-bit？是 ⇒ 布局事实；不是 ⇒ None。

    判据是**工件自己的 config**（quantization_config 字段），不是文件名、
    不是目录名、不是调用方说的。dict 形态（config.json 原文）与 transformers 的
    配置对象形态都认。
    """
    raw = config.get("quantization_config") if isinstance(config, dict) \
        else getattr(config, "quantization_config", None)
    if raw is None:
        return None

    def field(name: str, default: Any = None) -> Any:
        if isinstance(raw, dict):
            return raw.get(name, default)
        return getattr(raw, name, default)

    method = str(field("quant_method") or "").lower().replace("_", "")
    if "bitsandbytes" not in method:
        return None
    bits = field("bits")
    if bits is None:
        four_bit = bool(field("load_in_4bit")) or bool(field("_load_in_4bit"))
        bits = 4 if four_bit else None
    bits_int = int(bits) if isinstance(bits, int) else 0
    if bits_int != 4:
        return None
    quant_type = str(field("quant_type") or field("bnb_4bit_quant_type") or "nf4")
    double = field("double_quant")
    if double is None:
        double = field("bnb_4bit_use_double_quant")
    return {
        "quant_method": "bitsandbytes",
        "bits": bits_int,
        "quant_type": quant_type,
        "double_quant": bool(double),
    }


# --------------------------------------------------------------------- 解码
def _nibble_indices(packed: Any, nibble_order: str) -> Any:
    """一个字节 ⇒ 两个 4-bit 码（顺序由布局表决定）。"""
    import torch
    flat = packed.reshape(-1).to(torch.int64)
    high = flat >> 4
    low = flat & 0x0F
    if nibble_order == "high_first":
        pairs = torch.stack((high, low), dim=1)
    elif nibble_order == "low_first":
        pairs = torch.stack((low, high), dim=1)
    else:
        raise UnsupportedQuantization("布局表里的 nibble 顺序 %r 不认" % nibble_order)
    return pairs.reshape(-1)


def _flat_scales(absmax: Any, blocksize: int, total: int) -> Any:
    """行主序平铺的块标量（块 = 连续的 blocksize 个元素）。"""
    import torch
    scales = absmax.reshape(-1)
    if int(scales.numel()) * int(blocksize) < int(total):
        raise UnsupportedQuantization(
            "块标量个数不够：%d 个标量 × 块长 %d < 元素数 %d"
            % (int(scales.numel()), int(blocksize), int(total)))
    return scales.repeat_interleave(int(blocksize))[:int(total)]


def _row_scales(absmax: Any, blocksize: int, shape: Tuple[int, ...]) -> Any:
    """沿最后一维分块的块标量（每行各自起块）。"""
    import torch
    rows = int(shape[0])
    cols = int(shape[1]) if len(shape) > 1 else 1
    per_row = -(-cols // int(blocksize))
    scales = absmax.reshape(-1)
    if int(scales.numel()) != rows * per_row:
        raise UnsupportedQuantization(
            "块标量个数 %d 与「每行 %d 块 × %d 行 = %d」对不上"
            % (int(scales.numel()), per_row, rows, rows * per_row))
    row_index = torch.arange(rows).unsqueeze(1)
    col_index = torch.arange(cols).unsqueeze(0) // int(blocksize)
    index = (row_index * per_row + col_index).reshape(-1)
    return scales[index]


def _dequantize_nested(absmax: Any, nested_absmax: Any, nested_map: Any,
                        nested_blocksize: int, nested_index: str, offset: float) -> Any:
    """双重量化：把 int8 的块标量按嵌套码本还原成浮点块标量。"""
    import torch
    codes = absmax.reshape(-1)
    lut = nested_map.reshape(-1).to(torch.float32)
    if nested_index == "unsigned_byte":
        index = codes.to(torch.int64) & 0xFF
    elif nested_index == "signed_plus_offset":
        index = codes.to(torch.int64) + int(lut.numel() // 2)
    else:
        raise UnsupportedQuantization("布局表里的嵌套索引约定 %r 不认" % nested_index)
    values = lut[index]
    mins = nested_absmax.reshape(-1).to(torch.float32)
    if int(mins.numel()) == 0:
        raise UnsupportedQuantization("双重量化缺嵌套块标量（nested_absmax）")
    group_index = torch.arange(int(values.numel())) // int(nested_blocksize)
    group_index = group_index.clamp(max=int(mins.numel()) - 1)
    return values * mins[group_index] + float(offset)


def dequantize_tensor(packed: Any, absmax: Any, *, code: List[float], blocksize: int,
                      shape: Optional[Tuple[int, ...]] = None, nested_absmax: Any = None,
                      nested_map: Any = None, nested_blocksize: int = 256,
                      nibble_order: str = "high_first", block_order: str = "row_major_flat",
                      nested_index: str = "unsigned_byte",
                      nested_offset: Optional[float] = None) -> Any:
    """packed(uint8) + 块标量 ⇒ 稠密张量。

    shape 给不出时返回**一维**稠密张量（由调用方按模型的期望形状整形）。
    """
    import torch
    if nested_absmax is not None and nested_map is not None:
        if nested_offset is None:
            raise UnsupportedQuantization(
                "双重量化的工件缺 nested_offset：块标量的偏移量无处可读，不折成 0")
        absmax = _dequantize_nested(absmax, nested_absmax, nested_map,
                                     int(nested_blocksize), nested_index,
                                     float(nested_offset))
    indices = _nibble_indices(packed, nibble_order)
    lut = torch.tensor(list(code), dtype=torch.float32)
    values = lut[indices]
    total = int(values.numel())
    if block_order == "row_major_flat":
        scales = _flat_scales(absmax, blocksize, total)
    elif block_order == "per_row":
        if shape is None:
            raise UnsupportedQuantization("按行分块需要形状，工件没给形状")
        scales = _row_scales(absmax, blocksize, shape)
    else:
        raise UnsupportedQuantization("布局表里的块序 %r 不认" % block_order)
    if int(scales.numel()) != total:
        raise UnsupportedQuantization(
            "块标量展开后是 %d 个，元素是 %d 个，对不上" % (int(scales.numel()), total))
    dense = values * scales
    if shape is None:
        return dense
    return dense.reshape(tuple(int(v) for v in shape))


# --------------------------------------------------------------------- 工件读取
def _split_key(key: str, container: Dict[str, Any]) -> Tuple[str, str]:
    """键 ⇒ (基名, 伴随项种类)。不是伴随项就是它自己。"""
    quant_state_key = str(container.get("quant_state_key") or "quant_state")
    for suffix in container.get("quant_state_suffixes") or ():
        marker = "." + quant_state_key + "." + str(suffix)
        if key.endswith(marker):
            return key[: -len(marker)], quant_state_key
    for name in ("quant_map_key", "nested_quant_map_key", "nested_absmax_key",
                 "absmax_key", "offset_key"):
        suffix = str(container.get(name) or "")
        if not suffix:
            continue
        marker = "." + suffix
        if key.endswith(marker):
            return key[: -len(marker)], suffix
    return key, ""


def _parse_state(blob: Any) -> Optional[Dict[str, Any]]:
    """quant_state 载荷 ⇒ 字典（读不出来就是 None，照实说，不猜）。"""
    if blob is None:
        return None
    try:
        raw = bytes(bytearray(int(v) for v in blob.reshape(-1).tolist()))
    except (TypeError, ValueError):
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    try:
        doc = json.loads(text)
    except ValueError:
        return None
    if isinstance(doc, dict) and isinstance(doc.get("quant_state"), dict):
        return dict(doc["quant_state"])
    if isinstance(doc, dict):
        return dict(doc)
    return None


def _shard_names(directory: str) -> List[str]:
    from . import weight_inference
    index = weight_inference.read_tensor_index(directory)
    if index.kind != weight_inference.CONTAINER_SAFETENSORS:
        raise UnsupportedQuantization(
            "4-bit 工件必须是 safetensors 容器；%s 是 %s 容器" % (directory, index.kind))
    return [str(item) for item in index.shards]


def _inventory(directory: str) -> Dict[str, Any]:
    """把工件里的张量分成：4-bit 主张量 / 伴随项 / 普通张量。"""
    from safetensors import safe_open
    container = _section("container")
    absmax_marker = "." + str(container.get("absmax_key"))
    shards = _shard_names(directory)
    names: List[str] = []
    dtypes: Dict[str, str] = {}
    for shard in shards:
        with safe_open(shard, framework="pt") as handle:
            for key in handle.keys():
                names.append(key)
                dtypes[key] = str(handle.get_slice(key).get_dtype())
    bases = set()
    for key in names:
        if key.endswith(absmax_marker):
            bases.add(key[: -len(absmax_marker)])
    packed: Dict[str, Any] = {}
    companions: Dict[str, Dict[str, Any]] = {}
    plain: Dict[str, Any] = {}
    for shard in shards:
        with safe_open(shard, framework="pt") as handle:
            for key in handle.keys():
                base, kind = _split_key(key, container)
                if kind:
                    companions.setdefault(base, {})[kind] = handle.get_tensor(key)
                elif base in bases:
                    packed[base] = handle.get_tensor(key)
                else:
                    plain[key] = handle.get_tensor(key)
    return {"packed": packed, "companions": companions, "plain": plain,
            "dtypes": dtypes, "container": container}


def _declared_codebook(tensor: Any, base: str) -> Optional[List[float]]:
    """工件自己声明的码本：bitsandbytes 把 quant_state.code 写成 <base>.quant_map 张量。

    读不出来或不是 16 个值，就是「这个工件的口径读不了」：报具名缺口，不猜，也不静默
    改用布局表的兜底。
    """
    if tensor is None:
        return None
    try:
        values = [float(v) for v in tensor.reshape(-1).tolist()]
    except (AttributeError, TypeError, ValueError) as error:
        raise UnsupportedQuantization(
            "4-bit 张量 %s 的 quant_map 读不出来：%s" % (base, error))
    if len(values) != 16:
        raise UnsupportedQuantization(
            "4-bit 张量 %s 的 quant_map 有 %d 个值；4-bit 码本必须是 16 个"
            % (base, len(values)))
    return values


def _nested_offset(state: Optional[Dict[str, Any]], item: Dict[str, Any],
                   container: Dict[str, Any]) -> Optional[float]:
    """双重量化的偏移量：bitsandbytes 把它写进 quant_state 的 nested_offset。

    优先读工件自己声明的值；工件没声明时看 <base>.offset 伴随张量；两处都没有就是
    「这个工件的口径读不了」，由调用方报具名缺口，不折成 0。
    """
    if state:
        declared = state.get(str(container.get("nested_offset_state_key")))
        if declared is not None:
            return float(declared)
    companion = item.get(str(container.get("offset_key")))
    if companion is not None:
        return float(companion.reshape(-1)[0])
    return None


def decode_checkpoint(directory: str, quant: Dict[str, Any],
                      shapes: Optional[Dict[str, Tuple[int, ...]]] = None) -> Dict[str, Any]:
    """读一个 4-bit 工件 ⇒ 解开的稠密张量 + 元信息。

    shapes 是**模型自己**期望的形状（{张量名: 形状}）：工件没带 quant_state 时
    用它整形；工件带了 quant_state 时用它**对账**（对不上就报 undetermined，不硬掰）。
    """
    inventory = _inventory(directory)
    container = inventory["container"]
    pack = packing()
    out: Dict[str, Any] = {}
    meta: Dict[str, Any] = {"decoded": [], "unreadable_state": []}
    for base, tensor in sorted(inventory["packed"].items()):
        item = inventory["companions"].get(base) or {}
        blob = item.get(str(container.get("quant_state_key")))
        state = _parse_state(blob)
        if state is None:
            meta["unreadable_state"].append(base)
        code = None
        blocksize = int(pack.get("blocksize"))
        shape = None
        if state:
            values = state.get("code")
            if isinstance(values, list) and values:
                code = [float(v) for v in values]
            if state.get("blocksize") is not None:
                blocksize = int(state["blocksize"])
            if isinstance(state.get("shape"), list) and state["shape"]:
                shape = tuple(int(v) for v in state["shape"])
        if code is None:
            code = _declared_codebook(item.get(str(container.get("quant_map_key"))), base)
        if code is None:
            code = codebook_for(str(quant.get("quant_type") or "nf4"))
        expected = (shapes or {}).get(base)
        if shape is None and expected is not None:
            shape = tuple(int(v) for v in expected)
        if shape is not None and expected is not None and tuple(shape) != tuple(expected):
            raise UndeterminedArtifact(
                "4-bit 张量 %s 的形状对不上：工件说 %s，模型要 %s"
                % (base, tuple(shape), tuple(expected)),
                edges=[MissingEdge("4bit-shape", base, "工件与模型的形状不一致")])
        dense = dequantize_tensor(
            tensor, item.get(str(container.get("absmax_key"))),
            code=code, blocksize=blocksize, shape=shape,
            nested_absmax=item.get(str(container.get("nested_absmax_key"))),
            nested_map=item.get(str(container.get("nested_quant_map_key"))),
            nested_blocksize=int(pack.get("nested_blocksize")),
            nibble_order=str(pack.get("nibble_order")),
            block_order=str(pack.get("block_order")),
            nested_index=str(pack.get("nested_index")),
            nested_offset=_nested_offset(state, item, container))
        out[base] = dense
        meta["decoded"].append(base)
    for key, tensor in sorted(inventory["plain"].items()):
        out[key] = tensor
    return {"tensors": out, "meta": meta}


# --------------------------------------------------------------------- 拒绝口径
class UnsupportedQuantization(IngestRefusal):
    """这个量化口径 Atlas 现在**不解**（要补的那段数学写在这里，不藏）。"""

    status = "needs_backend"

    def __init__(self, reason: str, *, backend: Optional[str] = None,
                 caliber: str = "hf-4bit", **kw: Any) -> None:
        # 缺口是「这个口径的可调用后端」，不是某一个厂商包：后端名由调用方 /
        # 工件声明的口径协商进来（backend=...），没协商时这条边按口径本身命名。
        name = str(backend).strip() if backend else "%s-decode" % caliber
        kw.setdefault("edges", [MissingEdge("backend:%s" % name, caliber, reason)])
        super().__init__(reason, **kw)
