"""atlas_runtime.weights_families —— **GGUF 夹具写入 + 声明入口**

`weights.py` 已经有：通用 GGUF v3 容器解析 + 统一读源入口 + 结构声明（经 Rust
`weights.structure` operation，名单在 `crates/atlas-weights/data/` 的数据文件里）。
本文件只做两件事：

  1. `write_gguf()` —— 写一个**真正合法**的 GGUF v3 文件（夹具用）
  2. `declare_weights()` —— 读源 → 结构 → 声明，一步到位

**这里一个名字都没有**（设计 §2.5 点名本文件的家族键表、§3.2 PY-5「不得维护模型家族表」、
§5 阶段 4 验收 1）：张量名模板、层前缀、元数据键、量化类型、夹具规格全部写在两份数据表里——

  * `atlas_runtime/data/gguf_container.json` —— 容器格式事实（类型号 / struct 码 /
    块量化布局 / 默认对齐）；
  * `atlas_runtime/data/gguf_fixture_layouts.json` —— 布局数据（层集合代数、张量组、
    元数据键模板、夹具规格）。

Python 侧只留通用逻辑：解析层集合、展开张量组、格式化名字与维度、按类型表写字节。
新增一个家族 = 在布局表里加一条 layout（或复用已登记的张量组），不改这个文件。
读取由 `atlas_runtime/data_tables.py` 完成：表或键不在 ⇒ ``MissingTable``，
不返回空表、不补默认值（PY-6）。

---

## 归并规则的结构性约束（决定了夹具命名，动手前先读这段）

Rust 侧 `weights.structure` 的层内归并**只认层号之后的第一个组件**（下称 *tail*）来定角色
（规则表 `crates/atlas-weights/data/weight_structure_rules.json` 的 ``merge_rules``）：含
``norm`` 的 tail ⇒ norm-like；``attn_qkv`` / ``ssm_`` 开头 ⇒ ssm-like；``attn_gate`` 看同层
有无融合 QKV；``attn_`` 开头 ⇒ attention-like；``ffn_gate_inp`` ⇒ moe-router；``ffn_gate``
含 ``exps`` ⇒ moe-expert；``ffn_`` 开头 ⇒ mlp-like；其余 ⇒ other。

两条推论（决定了布局数据里的命名，不改变归并逻辑本身）：

* 模式表里登记的 role 对层内张量不起作用（只对根级张量起作用）⇒ 想让某个模块被认出来，
  **模块名必须落在 tail 上**（所以 gpt2 风格用 ``attn_c_attn`` / ``ffn_c_fc`` / ``ln_1_norm``，
  HF 原名 ``attn.c_attn`` 的 tail 是 "attn"，会被判成 other）。
* 同一层内 tail 相同的张量会塌成一个块 ⇒ 专家号必须进 tail
  (``ffn_gate_exps{E}.exps.{E}.*``)，否则 E 个专家塌成一块、专家数只能退回 metadata。

这两条是 ``weights.structure`` 现有归并规则的边界；布局数据只做「命名对齐」，不碰归并本身。
"""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import data_tables, weights

__all__ = [
    "FIXTURE_SPECS", "write_gguf", "declare_weights", "build_fixture", "FIXTURE_DIR",
    "fixture_specs", "layout_ids", "tensor_type",
]

FIXTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")

#: 两份数据表的名字（表内容不写在这里，见模块 docstring）
CONTAINER_TABLE = "gguf_container"
LAYOUT_TABLE = "gguf_fixture_layouts"


def _table(key: str) -> Any:
    return data_tables.entries(LAYOUT_TABLE, key)


def _container(key: str) -> Any:
    return data_tables.entries(CONTAINER_TABLE, key)


def _table_path(name: str) -> str:
    return os.path.join(data_tables.DATA_DIR, "%s.json" % name)


def tensor_type(quant: str) -> Dict[str, Any]:
    """所选张量类型的格式条目（按容器表里的 ``id`` 查；查不到 ⇒ 具名报错，不返回默认）。"""
    for entry in _container("tensor_types"):
        if entry.get("id") == quant:
            return dict(entry)
    known = sorted(str(entry.get("id")) for entry in _container("tensor_types"))
    raise data_tables.MissingTable("没有量化类型 %r（容器表登记了 %s）" % (quant, known),
                                   [_table_path(CONTAINER_TABLE)])


def _layout(plan: "_Plan") -> Dict[str, Any]:
    """本次写入用哪套布局：显式 ``layout`` → 按架构查 → 表里的兜底布局。"""
    layouts = _table("layouts")
    wanted = plan.layout
    if not wanted:
        wanted = _table("layout_by_arch").get(plan.arch) or str(_table("fallback_layout"))
    if wanted not in layouts:
        raise data_tables.MissingTable(
            "布局表里没有 layout %r（架构 %r 用它写不出张量清单；已登记 %s）"
            % (wanted, plan.arch, sorted(layouts)), [_table_path(LAYOUT_TABLE)])
    return dict(layouts[wanted])


# --------------------------------------------------------------------------- GGUF v3 写入
def _w_str(f, s: str) -> None:
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def _w_value(f, v: Any) -> None:
    """写一个 metadata 值（类型号取自容器表；那是容器格式事实，不是模型对象名）。"""
    types = _container("metadata_value_types")
    if isinstance(v, bool):
        f.write(struct.pack("<I", int(types["boolean"])))
        f.write(struct.pack("<B", 1 if v else 0))
    elif isinstance(v, int):
        limit = int(_container("metadata_int_switch")["unsigned32_below"])
        if 0 <= v < limit:
            f.write(struct.pack("<I", int(types["uint32"])))
            f.write(struct.pack("<I", v))
        else:
            f.write(struct.pack("<I", int(types["uint64"])))
            f.write(struct.pack("<Q", v))
    elif isinstance(v, float):
        f.write(struct.pack("<I", int(types["float32"])))
        f.write(struct.pack("<f", v))
    elif isinstance(v, str):
        f.write(struct.pack("<I", int(types["string"])))
        _w_str(f, v)
    elif isinstance(v, (list, tuple)):
        # 数组的元素类型由元素本身定（容器只规定编码方式，不规定内容）；
        # 字符串/浮点数组要按各自的类型码写。
        items = list(v)
        f.write(struct.pack("<I", int(types["array"])))
        if items and isinstance(items[0], str):
            f.write(struct.pack("<I", int(types["string"])))
        elif items and isinstance(items[0], float):
            f.write(struct.pack("<I", int(types["float32"])))
        else:
            f.write(struct.pack("<I", int(_container("array_element_type"))))
        f.write(struct.pack("<Q", len(items)))
        for x in items:
            if isinstance(x, str):
                _w_str(f, x)
            elif isinstance(x, float):
                f.write(struct.pack("<f", x))
            else:
                f.write(struct.pack("<I", int(x)))
    else:
        raise TypeError("不支持的 metadata 值类型：%r" % type(v))


def _n_elements(dims: Sequence[int]) -> int:
    n = 1
    for d in dims:
        n *= int(d)
    return n


def _block_bytes(entry: Dict[str, Any]) -> int:
    """块量化每块字节数 = 容器表登记的 block_bytes（标准块布局的总宽）。"""
    if "block_bytes" in entry:
        return int(entry["block_bytes"])
    return int(entry["nibble_bytes"]) + struct.calcsize("<" + str(entry["scale_struct"]))


def _tensor_bytes(entry: Dict[str, Any], n: int) -> int:
    if "element_struct" in entry:
        return n * struct.calcsize("<" + str(entry["element_struct"]))
    if "block_elements" in entry:
        return (n // int(entry["block_elements"])) * _block_bytes(entry)
    raise data_tables.MissingTable(
        "容器表的类型条目既没有 element_struct 也没有块布局", [_table_path(CONTAINER_TABLE)])


def _block_elements(entry: Dict[str, Any]) -> Optional[int]:
    """块长；定宽类型没有块 ⇒ ``None``（调用方据此决定要不要落回 fallback 类型）。"""
    value = entry.get("block_elements")
    return None if value is None else int(value)


def _block_segments(entry: Dict[str, Any]) -> List[Tuple[str, int, int]]:
    """容器表登记的**标准块布局**：[(role, offset, bytes)]（缩放因子在前、码在后）。"""
    segments = entry.get("segments") or []
    if not segments:
        raise data_tables.MissingTable(
            "容器表的类型条目 %r 没有 segments（块布局是格式事实，缺了写不出标准块）"
            % entry.get("id"),
            [_table_path(CONTAINER_TABLE)])
    return [(str(seg["role"]), int(seg["offset"]), int(seg["bytes"]))
            for seg in segments]


def _write_tensor_data(f, entry: Dict[str, Any], n: int, seed: int) -> None:
    """写一段**可被 ggml 解码**的张量数据（内容是确定性伪随机，不承载语义）。"""
    state = seed & 0xFFFFFFFF

    def nxt(mod: int) -> int:
        nonlocal state
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        return state % mod

    if "element_struct" in entry:
        code = str(entry["element_struct"])
        vals = [float(nxt(9) - 4) * 0.01 for _ in range(n)]
        f.write(struct.pack("<%d%s" % (n, code), *vals))
    else:                                   # 块量化：按容器表登记的**标准块布局**写
        scale = "<" + str(entry["scale_struct"])
        block_bytes = int(entry["block_bytes"])
        layout = _block_segments(entry)
        codes_width = max((width for role, _off, width in layout if role == "codes"),
                          default=0)
        for _ in range(n // int(entry["block_elements"])):
            chunk = bytearray(block_bytes)
            for role, offset, width in layout:
                if role == "scale":
                    chunk[offset:offset + width] = struct.pack(scale, 1.0)
                elif role == "codes":
                    for j in range(codes_width):
                        a = 8 + (nxt(17) - 8)
                        b = 8 + (nxt(17) - 8)
                        chunk[offset + j] = (a & 0x0F) | ((b & 0x0F) << 4)
                else:
                    chunk[offset:offset + width] = b"\x00" * width
            f.write(bytes(chunk))


# --------------------------------------------------------------------------- 张量布局
@dataclass
class _Plan:
    """一次写入的**形状计划**：字段名即布局表里引用的键（数据按名字取值）。"""

    arch: str
    n_layers: int
    width: int
    n_heads: int
    n_kv_heads: int
    vocab: int
    ctx: int
    ffn_dim: int
    head_dim: int
    n_experts: int
    n_experts_per_tok: int
    layout: Optional[str] = None
    moe_layer_ids: List[int] = field(default_factory=list)
    moe_ffn_dim: int = 0
    full_attention_interval: int = 4
    ssm_inner: int = 0
    ssm_rank: int = 48
    ssm_conv_kernel: int = 4
    ssm_state: int = 128
    write_width_meta: bool = True
    qk_norm: bool = False
    ffn_norm: bool = False


def resolve_layer_sets(plan: _Plan) -> Dict[str, List[int]]:
    """按布局表的 ``layer_set_rules`` 解出每个层集合（纯集合代数，无家族分支）。

    规则形态全部由数据给：``range_plan_field`` ⇒ 0..N-1；再加 ``interval_plan_field``
    (+``interval_offset``) ⇒ 周期命中的层；``explicit_plan_field`` ⇒ 计划里已有的层号；
    ``complement_of`` ⇒ 另一个集合的补。规则可互相引用 ⇒ 迭代到不再新增为止。
    """
    rules = _table("layer_set_rules")
    universe = list(range(int(plan.n_layers)))
    resolved: Dict[str, List[int]] = {}
    pending = dict(rules)
    for _ in range(len(pending) + 1):
        for name in sorted(pending):
            rule = pending[name]
            if "complement_of" in rule:
                base = str(rule["complement_of"])
                if base not in resolved:
                    continue
                resolved[name] = sorted(set(universe) - set(resolved[base]))
            elif "explicit_plan_field" in rule:
                given = getattr(plan, str(rule["explicit_plan_field"])) or []
                resolved[name] = sorted({int(i) for i in given if 0 <= int(i) < len(universe)})
            elif "range_plan_field" in rule:
                if "interval_plan_field" not in rule:
                    resolved[name] = list(universe)
                else:
                    step = int(getattr(plan, str(rule["interval_plan_field"])))
                    if step <= 0:
                        raise ValueError("层集合 %r 的间隔字段 %s=%d 不是正数"
                                         % (name, rule["interval_plan_field"], step))
                    offset = int(rule["interval_offset"]) if "interval_offset" in rule else 0
                    resolved[name] = [i for i in universe if (i + offset) % step == 0]
            else:
                raise data_tables.MissingTable(
                    "layer_set_rules[%r] 不是 range / explicit / complement_of 任何一种形态" % name,
                    [_table_path(LAYOUT_TABLE)])
        pending = {k: v for k, v in pending.items() if k not in resolved}
        if not pending:
            return resolved
    raise data_tables.MissingTable(
        "层集合规则有解不开的循环引用：%s" % sorted(pending), [_table_path(LAYOUT_TABLE)])


def _dim_of(factors: Sequence[Any], plan: _Plan) -> int:
    """一个 ggml 维度 = 因子连乘（因子是计划字段名或常数）；整数形状算术，不改任何数值。"""
    value = 1
    for factor in factors:
        value *= int(getattr(plan, factor) if isinstance(factor, str) else factor)
    return value


def _render(name: str, pre: str, expert: Optional[int]) -> str:
    return str(name).format(pre=pre, expert="" if expert is None else expert)


def _group_tensors(group: Sequence[Dict[str, Any]], plan: _Plan, pre: str,
                   expert: Optional[int]) -> List[Tuple[str, List[int]]]:
    out: List[Tuple[str, List[int]]] = []
    for spec in group:
        dims = [_dim_of(factors, plan) for factors in spec["dims"]]
        out.append((_render(spec["name"], pre, expert), dims))
    return out


def _selected(entry: Dict[str, Any], plan: _Plan) -> bool:
    """一条条目这次要不要展开（布尔旗标 / 正数两种数据形态，都不是家族分支）。"""
    if "when_plan_flag" in entry and not bool(getattr(plan, str(entry["when_plan_flag"]))):
        return False
    if "when_plan_positive" in entry and not int(
            getattr(plan, str(entry["when_plan_positive"]))) > 0:
        return False
    return True


def _build_tensors(plan: _Plan) -> List[Tuple[str, List[int]]]:
    """按布局数据展开 (张量名, ggml ne 维度) 列表。**ne[0] = 输入维**（ggml 线性层约定）。"""
    groups = _table("tensor_groups")
    layout = _layout(plan)
    out: List[Tuple[str, List[int]]] = []
    for group_name in layout["root_groups"]:
        out += _group_tensors(groups[str(group_name)], plan, pre="", expert=None)

    sets = resolve_layer_sets(plan)
    for index in range(int(plan.n_layers)):
        pre = str(layout["layer_prefix"]).format(index=index)
        for entry in layout["layer_groups"]:
            wanted = str(entry["set"])
            if wanted not in sets:
                raise data_tables.MissingTable(
                    "layout[%r] 的 layer_groups 引用了未登记的层集合 %r"
                    % (layout.get("why", "?"), wanted), [_table_path(LAYOUT_TABLE)])
            if index not in sets[wanted] or not _selected(entry, plan):
                continue
            group = groups[str(entry["group"])]
            if entry.get("repeat_experts"):
                for expert in range(int(plan.n_experts)):
                    out += _group_tensors(group, plan, pre=pre, expert=expert)
            else:
                out += _group_tensors(group, plan, pre=pre, expert=None)
    return out


def _build_meta(plan: _Plan, quant: str, extra_meta: Optional[dict]) -> Dict[str, Any]:
    """元数据键 = 公共段 + 布局自己的尾段（顺序即口径：它进文件与 ggml 解析顺序）。"""
    entries = list(_table("meta_common")) + list(_layout(plan)["meta_tail"])
    selected = tensor_type(quant)
    meta: Dict[str, Any] = {}
    for entry in entries:
        if not _selected(entry, plan):
            continue
        key = str(entry["key"]).format(arch=plan.arch)
        if "plan_field" in entry:
            meta[key] = getattr(plan, str(entry["plan_field"]))
        elif "constant" in entry:
            meta[key] = entry["constant"]
        elif "from_tensor_type" in entry:
            meta[key] = selected[str(entry["from_tensor_type"])]
        else:
            raise data_tables.MissingTable(
                "元数据条目 %r 没有 plan_field / constant / from_tensor_type 任一取值形态" % key,
                [_table_path(LAYOUT_TABLE)])
    if extra_meta:
        meta.update(extra_meta)
    return meta


def write_gguf(path: str, *, arch: str, n_layers: int, width: int, n_heads: int, n_kv_heads: int,
               n_experts: int, n_experts_per_tok: int, vocab: int, ctx: int,
               extra_meta: Optional[dict] = None, quant: str = "f16",
               ffn_dim: Optional[int] = None, moe_layer_ids: Optional[Sequence[int]] = None,
               moe_ffn_dim: Optional[int] = None, full_attention_interval: int = 4,
               ssm_inner: int = 0, ssm_rank: int = 48, ssm_conv_kernel: int = 4,
               ssm_state: int = 128, write_width_meta: bool = True,
               qk_norm: bool = False, ffn_norm: bool = False,
               layout: Optional[str] = None,
               alignment: Optional[int] = None, seed: int = 7) -> Dict[str, Any]:
    """写一个**真正合法的 GGUF v3 文件**（header + metadata KV + 张量索引 + 数据）。

    返回 {"path", "n_params", "n_tensors", "bytes", "meta"}，供自检做自洽比对。
    ``layout=None`` 时按布局表的 ``layout_by_arch`` 查，查不到用 ``fallback_layout``
    （与名单搬出前「未登记架构走骨架布局」的行为一致，不缩窄可表达对象）。
    """
    selected = tensor_type(quant)
    if n_heads <= 0 or width % n_heads != 0:
        raise ValueError("宽度必须能被头数整除")
    if alignment is None:
        alignment = int(_container("default_alignment"))
    head_dim = width // n_heads
    plan = _Plan(
        arch=arch, n_layers=n_layers, width=width, n_heads=n_heads, n_kv_heads=n_kv_heads,
        vocab=vocab, ctx=ctx, ffn_dim=ffn_dim if ffn_dim else max(1, width // 4),
        head_dim=head_dim, n_experts=n_experts, n_experts_per_tok=n_experts_per_tok,
        layout=layout,
        moe_layer_ids=list(moe_layer_ids) if moe_layer_ids is not None
        else (list(range(n_layers)) if n_experts > 0 else []),
        moe_ffn_dim=moe_ffn_dim or (ffn_dim if ffn_dim else max(1, width // 4)),
        full_attention_interval=full_attention_interval, ssm_inner=ssm_inner or 2 * head_dim,
        ssm_rank=ssm_rank, ssm_conv_kernel=ssm_conv_kernel, ssm_state=ssm_state,
        write_width_meta=write_width_meta, qk_norm=qk_norm, ffn_norm=ffn_norm,
    )
    tensors = _build_tensors(plan)
    meta = _build_meta(plan, quant, extra_meta)

    # 张量类型：块量化要求**行长 ne[0]** 是块长的整数倍（ggml 的硬约束），
    # 不满足的行落回容器表登记的 quant_fallback（GGUF 允许逐张量不同类型）
    fallback = tensor_type(str(_container("quant_fallback")))
    per_block = _block_elements(selected)
    kinds: List[Dict[str, Any]] = []
    for _name, dims in tensors:
        if per_block is None or int(dims[0]) % per_block == 0:
            kinds.append(selected)
        else:
            kinds.append(fallback)

    # 排布：每个张量按 alignment 对齐
    offsets: List[int] = []
    cur = 0
    for kind, (_name, dims) in zip(kinds, tensors):
        offsets.append(cur)
        cur += _tensor_bytes(kind, _n_elements(dims))
        cur = (cur + alignment - 1) // alignment * alignment
    data_bytes = cur

    with open(path, "wb") as f:
        f.write(str(_container("magic")).encode("utf-8"))
        f.write(struct.pack("<IQQ", 3, len(tensors), len(meta)))
        for key, value in meta.items():
            _w_str(f, key)
            _w_value(f, value)
        for (name, dims), kind, off in zip(tensors, kinds, offsets):
            _w_str(f, name)
            f.write(struct.pack("<I", len(dims)))
            f.write(struct.pack("<" + "Q" * len(dims), *[int(d) for d in dims]))
            f.write(struct.pack("<IQ", int(kind["ggml_type"]), off))
        pad = (alignment - (f.tell() % alignment)) % alignment
        f.write(b"\x00" * pad)
        data_start = f.tell()          # 张量 offset 是相对数据段起点的
        for i, ((_name, dims), kind) in enumerate(zip(tensors, kinds)):
            f.seek(data_start + offsets[i])
            _write_tensor_data(f, kind, _n_elements(dims), seed + i * 7919)
        f.seek(0, os.SEEK_END)

    return {
        "path": path, "n_tensors": len(tensors), "n_params": sum(_n_elements(d) for _n, d in tensors),
        "bytes": os.path.getsize(path), "data_bytes": data_bytes, "meta": meta,
    }


# --------------------------------------------------------------------------- 声明入口
def declare_weights(path: str) -> Dict[str, Any]:
    """一步到位：读源 → 结构 → **声明层同形状的 dict**。"""
    src = weights.source_from_path(path)
    structure = weights.resolve_structure(src)
    return weights.structure_to_declaration(structure)


# --------------------------------------------------------------------------- 夹具
def fixture_specs() -> Dict[str, Dict[str, Any]]:
    """小模型夹具规格（写在布局表里；这里是通用读取）。

    尺寸都压到 8 MB 以内（Q4_0 量化 ⇒ 每参数 0.5625 字节）。每条 ``spec`` 直接作为
    ``write_gguf`` 的关键字参数 ⇒ 加一个夹具 = 加一段数据，不改代码。
    """
    bag = _table("fixtures")
    return {str(name): dict(row["spec"]) for name, row in bag.items()}


def layout_ids() -> List[str]:
    """布局表里登记的布局名（报告与自检用；不据名字选算术）。"""
    return sorted(_table("layouts"))


def __getattr__(name: str) -> Any:
    """PEP 562：``FIXTURE_SPECS`` 走惰性读取（模块导入不碰磁盘，PY-10 无副作用）。"""
    if name == "FIXTURE_SPECS":
        return fixture_specs()
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


def build_fixture(name: str, out_dir: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
    """（重新）生成一个夹具文件，返回 write_gguf 的结果。"""
    specs = fixture_specs()
    if name not in specs:
        raise KeyError("未知夹具：%r（布局表里登记的是 %s）" % (name, sorted(specs)))
    out_dir = out_dir or FIXTURE_DIR
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name + ".gguf")
    if os.path.exists(path) and not force:
        from .weights import read_gguf_index
        meta, tensors, _ = read_gguf_index(path)
        n = sum(_n_elements(v[1]) for v in tensors.values())
        return {"path": path, "n_tensors": len(tensors), "n_params": n,
                "bytes": os.path.getsize(path), "meta": meta, "reused": True}
    return write_gguf(path, **dict(specs[name]))
