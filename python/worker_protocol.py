"""worker_protocol -- worker 的线格式层（PROTOCOL §1.2）。

**为什么单独一个模块**：worker 的每个 op 都要把 atlas_runtime 的 Bundle 接成
「值内联 + 小端字节」的线格式；这一段是纯协议适配，与"读什么、算不算"无关。
设计 §3.2 PY-10 要求每个 worker op 一个模块 ⇒ 共享的适配代码也不能留在入口文件里
把入口撑成巨石。

本模块**不做任何算术**：值只做 dtype/字节序搬运（PY-1：派生算术归 IR 公式）。
契约身份一律来自 `atlas schema --all` 生成的登记表（PY-7），这里不写 schema 字面量。
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import time
import traceback
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

#: 一行里最多回几条逐行错误（再多就把剩下的折进一条汇总里）。
MAX_ROW_ERRORS = 10

#: 唯一协议事实源；路径从 __file__ 推导（worker 允许 ATLAS_RUNTIME_ROOT 指向
#: 另一份运行时，但协议数据不随运行时替换）。Rust `atlas-core` 用 include_str!
#: 消费同一份文件，CLI 用 `atlas protocol` 导出它。
_PROTOCOL_CONTRACT_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "atlas_runtime", "data", "worker_protocol.json")


@lru_cache(maxsize=1)
def worker_protocol_contract() -> Dict[str, Any]:
    """读唯一协议数据文件；不缓存成常量，避免两侧各写一份字面量。"""
    with open(_PROTOCOL_CONTRACT_FILE, encoding="utf-8") as handle:
        return json.load(handle)


def worker_protocol_version() -> str:
    """响应回这个版本，不回显请求里的版本——旧 worker 收到新版本请求会被
    Rust 侧判为版本不匹配，而不是双方互相回声造成假兼容。"""
    return str(worker_protocol_contract()["version"])


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


_now = now  # 兼容旧调用点（同一份时间格式，不另立）


def schema_id(kind: str) -> str:
    """契约 id 的唯一来源：`atlas_runtime.contract.generated`（由 `atlas schema --all` 生成）。

    **为什么惰性导入并现取**：Python 侧不许手写 `"atlas.<kind>/<n>"`（PY-7）；
    版本号跟着 Rust 类型走，不在这里复制。
    """
    from atlas_runtime.contract.generated import SCHEMA_IDS

    if kind not in SCHEMA_IDS:
        raise KeyError("生成的契约登记表里没有 kind %r（先跑 atlas schema --all）" % kind)
    return SCHEMA_IDS[kind]


def digest_json(obj: Any) -> str:
    """稳定内容摘要：排序键 + 紧凑分隔符 ⇒ 同一份内容永远同一个摘要。"""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def emit(obj: Dict[str, Any]) -> None:
    """写一行响应并立刻 flush。

    **为什么每行都 flush**：Rust 侧是流式读的（worker 还在跑，Rust 已经要拿到第一行），
    攒在缓冲区里会让控制面以为 worker 卡住了。
    """
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def error_line(exc: BaseException, where: str = "", hint: str = "") -> Dict[str, Any]:
    """把异常变成一条 error 响应（PROTOCOL §1.2 的 error 形状）。

    **为什么带上 traceback 的最后一行**：只给一句 "AttributeError: ..." 没法定位；
    协议给的是「数据」，那就让数据里带着能定位的那一行（stderr 上还有完整栈）。
    """
    message = "%s: %s" % (type(exc).__name__, exc)
    # no_frame 的异常（命令面已点名字段类型）不需要再附帧：消息已自述。
    if sys.exc_info()[0] is not None and not getattr(exc, "no_frame", False):
        frames = traceback.format_exc(limit=12).strip().splitlines()
        places = [f.strip() for f in frames if f.strip().startswith("File ")]
        if places:
            message = "%s | %s" % (message, places[-1])
    variant = worker_protocol_contract()["variants"]["error"]
    return {variant: {"type": type(exc).__name__, "message": message,
                      "where": where, "hint": hint}}


def stream_refs(req: Dict[str, Any], *, operation: str = "") -> Dict[str, Any]:
    """构造 worker 响应变体内部的共享流引用（`StreamRefs`）。

    字段清单、接口名、通道名、缺省 operation 全部来自唯一协议数据文件；
    Rust 侧的 `StreamRefs` 与这里消费的是同一份声明。
    """
    contract = worker_protocol_contract()
    values = {
        "version": worker_protocol_version(),
        "interface": str(req.get("interface") or contract["interface"]),
        "operation": str(req.get("operation") or operation or req.get("op")
                         or contract["operation_fallback"]),
        "channel": str(req.get("channel") or contract["channels"]["stdout"]),
        "evidence_refs": list(req.get("evidence_refs") or []),
        "caliber_ref": req.get("caliber_ref"),
        "provenance_ref": req.get("provenance_ref"),
    }
    refs = {key: values[key] for key in contract["stream_ref_fields"]}
    return {key: value for key, value in refs.items() if value not in (None, [], "")}


def adapt_stream_row(row: Dict[str, Any], req: Dict[str, Any]) -> Dict[str, Any]:
    """把共享的流引用挂进对应响应变体的 payload 内部，保留全部旧字段。

    **为什么不能是顶层兄弟字段**：Rust 侧 `WorkerResponse` 是 externally-tagged
    enum，线上必须**恰好**是四种形状之一；共享引用是 `DoneInfo` / `ErrorInfo` /
    `ObserveEvent` 里的 `#[serde(flatten)]` 字段（`StreamRefs`），只能出现在变体
    payload **内部**，不能作为顶层兄弟字段（顶层多一个键就会被判成不合法的一行）。

    `bundle` 变体对应的 `BundleMeta` 没有 refs 槽位，所以 bundle 行原样返回；
    其余变体若 payload 不是 dict（形状已经坏了），也原样返回，让 Rust 侧报出
    真实的协议错误而不是在这里被吞掉。
    """
    contract = worker_protocol_contract()
    out = dict(row)
    kind = next(iter(row), contract["operation_fallback"])
    if kind in set(contract["referenced_variants"]) and isinstance(out.get(kind), dict):
        payload = dict(out[kind])
        payload.update(stream_refs(req, operation="%s%s" % (contract["operation_prefix"], kind)))
        out[kind] = payload
    return out


def all_integral(arr: Any) -> bool:
    """数组里的每个数都是整数（用于「源是整数、搬运后仍是整数 ⇒ 保持 i64」）。"""
    import numpy as np

    if arr.size == 0:
        return True
    if not np.issubdtype(arr.dtype, np.number):
        return False
    if not np.all(np.isfinite(arr)):
        return False
    return bool(np.all(np.equal(np.mod(arr, 1), 0)))


def encode_value(value: Any, src_dtype: str = "") -> Dict[str, Any]:
    """把值编码成 ``{"dtype","shape","data_base64"}``。

    **为什么显式写小端**：协议要求 little-endian 原始字节，
    而 ``numpy.tobytes()`` 给的是**本机字节序**；靠 x86 的运气不是契约。
    """
    import numpy as np

    arr = np.asarray(value)
    if arr.dtype == np.bool_:
        arr = arr.astype(np.int64)
    if np.issubdtype(arr.dtype, np.floating):
        dtype = "f32" if arr.dtype == np.float32 else "f64"
    elif np.issubdtype(arr.dtype, np.integer):
        dtype = "i64"
        arr = arr.astype(np.int64)
    else:
        raise ValueError("值的 dtype %r 不在协议允许的集合内（f32 / f64 / i64）" % (arr.dtype,))

    if dtype == "f64" and src_dtype.startswith(("int", "uint")) and all_integral(arr):
        dtype = "i64"
        arr = arr.astype(np.int64)

    if dtype in ("f32", "f64") and arr.size and bool(np.isinf(arr).any()):
        # PROTOCOL §1.3.7：Inf 一律是 bug（NaN 可以出现在「确实没值」的单元里）。
        raise ValueError("值里出现了 Inf（协议 §1.3.7：Inf 一律是 bug）")

    arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
    return {"dtype": dtype, "shape": [int(d) for d in arr.shape],
            "data_base64": base64.b64encode(arr.tobytes()).decode("ascii")}


def wire_value(bundle: Any) -> Tuple[Any, int]:
    """把运行时的「批次维」压掉，返回 (值, 压掉了几维)。

    **为什么压**：运行时的批次恒为一行，于是「向量」探针给出的是 [1, N]
    （N = 位置数）；而协议 §1.3.3 要求「向量：轴标签长度 == shape[0]」。
    批次维在协议里没有对应轴，留着就违反不变式 ⇒ 压成 [N]。
    压掉几维会记进 caliber.extra，不藏。
    """
    import numpy as np

    value = bundle.value
    try:
        arr = np.asarray(value)
    except Exception:
        return value, 0
    if bundle.kind == "vector" and arr.ndim == 2 and arr.shape[0] == 1:
        return arr.reshape(-1), 1
    return value, 0


def _bundle_doc(*, key: str, kind: str, unit: str, axes: Dict[str, Any],
                axis_of_dim: List[str], caliber: Dict[str, Any],
                provenance: Dict[str, Any], meta: Dict[str, Any], value: Any,
                level: str, reference: Any = None,
                uncertainty: Any = None) -> Dict[str, Any]:
    """`atlas.bundle/2` 的唯一骨架：两条生产路径（运行时 Bundle / 计数读数）都走这里。"""
    doc = {"schema": schema_id("bundle"), "key": key, "kind": kind, "unit": unit,
           "level": level, "axes": axes, "axis_of_dim": axis_of_dim,
           "caliber": caliber, "meta": meta, "value": value}
    source = {key: val for key, val in provenance.items() if val not in ("", None)}
    if source:
        doc["provenance"] = source
    if reference is not None:
        doc["reference"] = reference
    if uncertainty is not None:
        doc["uncertainty"] = uncertainty
    return doc


def bundle_to_protocol(bundle: Any, *, src_dtype: str = "",
                       caliber: Optional[Dict[str, Any]] = None,
                       provenance: Optional[Dict[str, Any]] = None,
                       receipt: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """atlas_runtime 的 Bundle（值单独在对象里）⇒ PROTOCOL §1.2 的 bundle。"""
    cal = bundle.caliber
    cal_dict: Dict[str, Any] = {
        "estimator": cal.estimator or "unknown",
        "rowset": cal.rowset or "unknown",
        "n": int(cal.n),
        "aggregation": cal.aggregation or "unknown",
        "scope": cal.scope or "n/a",
        "extra": dict(cal.extra or {}),
    }
    if caliber:
        cal_dict.update(caliber)
    prov = bundle.provenance
    prov_dict: Dict[str, Any] = {
        "artifact": prov.artifact or "",
        "script": prov.script or "",
        "model_hash": prov.model_hash or "",
        "snapshot_id": prov.snapshot_id or "",
        "created": prov.created,
    }
    if provenance:
        prov_dict.update(provenance)
    if getattr(prov, "backend", None):
        prov_dict["backend"] = str(prov.backend)
    if getattr(prov, "code_version", None):
        prov_dict["code_version"] = str(prov.code_version)
    if "code_version" not in prov_dict:
        env_version = os.environ.get("ATLAS_CODE_VERSION")
        if env_version:
            prov_dict["code_version"] = str(env_version)
    if receipt:
        backend = receipt.get("backend")
        if backend:
            prov_dict["backend"] = str(backend)
    axes = {name: {"name": ax.name, "labels": list(ax.labels)}
            for name, ax in (bundle.axes or {}).items()}
    axis_of_dim = list((bundle.axes or {}).keys())
    value, squeezed = wire_value(bundle)
    if squeezed:
        cal_dict["extra"] = dict(cal_dict.get("extra") or {})
        cal_dict["extra"]["wire_squeezed_batch_dim"] = squeezed
    if receipt:
        cal_dict["extra"] = dict(cal_dict.get("extra") or {})
        cal_dict["extra"]["execution_receipt"] = dict(receipt)
    doc = _bundle_doc(
        key=bundle.key, kind=bundle.kind, unit=bundle.unit, axes=axes,
        axis_of_dim=axis_of_dim, caliber=cal_dict, provenance=prov_dict,
        meta=dict(bundle.meta or {}), value=encode_value(value, src_dtype),
        level="l1", reference=getattr(bundle, "reference", None),
        uncertainty=getattr(bundle, "uncertainty", None))
    return doc


def plain_bundle(key: str, value: Any, *, kind: str = "scalar", unit: str = "count",
                 axes: Optional[Dict[str, Any]] = None, meta: Optional[Dict[str, Any]] = None,
                 caliber: Optional[Dict[str, Any]] = None,
                 provenance: Optional[Dict[str, Any]] = None,
                 src_dtype: str = "", level: str = "l1",
                 receipt: Optional[Dict[str, Any]] = None,
                 reference: Optional[Dict[str, Any]] = None,
                 uncertainty: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """造一个「协议形状」的 bundle（worker 自己产出的计数 / 读数，例如声明里的参数量）。"""
    cal = dict(caliber or {
        "estimator": "atlas_worker.declare",
        "rowset": "n/a",
        "n": 1,
        "aggregation": "none",
        "scope": "n/a",
        "extra": {},
    })
    if receipt:
        cal["extra"] = dict(cal.get("extra") or {})
        cal["extra"]["execution_receipt"] = dict(receipt)
    doc = _bundle_doc(
        key=key, kind=kind, unit=unit, axes=axes or {},
        axis_of_dim=list((axes or {}).keys()), caliber=cal,
        provenance=provenance or {},
        meta=meta or {}, value=encode_value(value, src_dtype), level=level,
        reference=reference, uncertainty=uncertainty)
    return doc


# --------------------------------------------------------------------------- worker op 的发现
#: worker op 的模块命名约定：模块 ``worker_op_<op>.py`` 提供函数 ``op_<op>``（PY-10）。
#: op 清单**由目录结构发现**：以前这里和入口各写一张 op 表（`WORKER_OPERATIONS` +
#: `handle()` 的 if 链），同一件事两份定义必然漂移，而且两份都是 PY-4 意义上的算子名单。
OP_MODULE_PREFIX = "worker_op_"
_OP_MODULE_SUFFIX = ".py"
_WORKER_DIR = os.path.dirname(os.path.abspath(__file__))


def _worker_ops_group() -> str:
    return f"{worker_protocol_contract()['interface']}_ops"


def worker_ops() -> List[str]:
    """已实现的 worker op 名（排序后稳定可复算）。"""
    from atlas_runtime.extensions import installed

    out: List[str] = []
    for entry in sorted(os.listdir(_WORKER_DIR)):
        if not entry.endswith(_OP_MODULE_SUFFIX) or entry.startswith("_"):
            continue
        stem = entry[: -len(_OP_MODULE_SUFFIX)]
        if stem.startswith(OP_MODULE_PREFIX):
            out.append(stem[len(OP_MODULE_PREFIX):])
    extensions = installed(_worker_ops_group())
    conflicts = set(out).intersection(extensions)
    if conflicts:
        raise ValueError(f"worker operation names already in use: {sorted(conflicts)}")
    return sorted([*out, *extensions])


def load_op_module(op: str) -> Any:
    """从已发现的操作加载内置模块或已安装的入口。"""
    import importlib
    from atlas_runtime.extensions import installed

    name = str(op or "")
    names = worker_ops()
    if name not in names:
        raise ValueError("未知 op %r：已实现的是 %s" % (name, ", ".join(names)))
    entry = installed(_worker_ops_group()).get(name)
    if entry is not None:
        return entry.load()
    return importlib.import_module("%s%s" % (OP_MODULE_PREFIX, name))


def operation_index(*, discovery: bool = False) -> list:
    """worker op 的组件索引行：名字来自发现，能力旗标来自每个 op 模块自己的声明。

    旗标默认值 = 「就绪、产读数、不重置」；``op_*`` 模块可以用
    ``operation_status`` / ``operation_readout`` / ``operation_reset`` /
    ``operation_synthetic`` 覆盖（声明式，不在这里抄一张表）。
    """
    ident = schema_id("component_index")
    rows = []
    from atlas_runtime.extensions import installed

    extensions = installed(_worker_ops_group())
    for op in worker_ops():
        module, blocked = None, None
        deferred = discovery and op in extensions
        if not deferred:
            try:
                module = load_op_module(op)
            except Exception as exc:
                if not discovery:
                    raise
                blocked = f"{type(exc).__name__}: {exc}"
        status = ("declared" if deferred else "unavailable" if blocked else
                  str(getattr(module, "operation_status", "ready")))
        readout = bool(getattr(module, "operation_readout", True)) if module else None
        reset = bool(getattr(module, "operation_reset", False)) if module else None
        synthetic = bool(getattr(module, "operation_synthetic", False)) if module else None
        worker = {
            "operation": op,
            "returns": (getattr(module, "output_schema", "application/json") if callable(module)
                        else getattr(module, "operation_returns", "worker_stream") if module else None),
            "module": (extensions[op].value if deferred else
                       getattr(module, "__module__", None) or getattr(module, "__name__", None)
                       or f"{OP_MODULE_PREFIX}{op}"),
        }
        for name in ("ports", "effect", "request", "required", "entry", "port_gap", "modes",
                     "goals","context","context_optional","subject","source_calls","evidence_check",
                     "description","when_not"):
            value = getattr(module, f"operation_{name}", None)
            if value is not None:
                worker[name] = value
        if op in extensions:
            from worker_discovery_metadata import declared_contract
            try:
                contract=declared_contract(extensions[op])
            except (OSError,ValueError,TypeError) as exc:
                contract=None
                blocked=str(exc)
                status="unavailable"
            if contract is not None:
                worker.update(contract,installed_contract=True)
        if worker.get("ports", {}).get("output") is not None:
            worker["returns"] = worker["ports"]["output"]
        if "ports" not in worker and "port_gap" not in worker:
            if deferred:
                worker["port_gap"] = "The installed extension is loaded on explicit invocation."
            elif blocked:
                worker["port_gap"] = f"Cannot import Worker declaration: {blocked}"
            else:
                worker["port_gap"] = "The Worker module does not declare stable typed ports."
        if blocked:
            worker["blocked"] = blocked
        rows.append({
            # ComponentRecord 必填 version（`component check-index` 按它比对漂移）。
            "schema": ident, "version": "1", "id": "operation.%s" % op,
            "kind": "operation", "name": op, "origin": "declared",
            "status": status, "synthetic": synthetic,
            "not_ready": status != "ready", "readout": readout, "reset": reset,
            "capabilities": {"readout": readout, "reset": reset},
            "extensions": {"worker": worker},
        })
    return rows


def mode_index(rows):
    """Discover discriminated requests published by each Worker under its original dispatcher."""
    results=[]
    for row in rows:
        parent=row["extensions"]["worker"]
        variants=parent.get("modes",{})
        signatures=set()
        for name,mode in variants.items():
            if not isinstance(name,str) or not name or "/" in name or not isinstance(mode,dict):
                raise ValueError(f"invalid Worker mode of {parent['operation']}")
            if set(mode)-{"request","ports","required","effect","port_gap","goals","context","context_optional","subject","source_calls","evidence_check","description","when_not"}:
                raise ValueError(f"invalid declaration fields for mode {name}")
            fixed=mode.get("request")
            ports=mode.get("ports") or {}
            if (not isinstance(fixed,dict) or not fixed or "op" in fixed or not ports.get("output")
                    or set(fixed).intersection(ports.get("inputs",{}))):
                raise ValueError(f"mode {name} needs a fixed request discriminator and separate typed ports")
            signature=json.dumps(fixed,sort_keys=True,allow_nan=False)
            if signature in signatures:
                raise ValueError(f"two modes of {parent['operation']} declare identical fixed requests")
            signatures.add(signature)
            address=parent["operation"]+"/"+name
            spec={k:parent[k] for k in ("operation","module","entry","installed_contract") if k in parent}
            spec.update(mode,mode=name,returns=ports["output"])
            results.append({**row,"id":"worker_mode:"+address,"name":address,"extensions":{"worker":spec}})
    return results


# 组件索引信封的构造留在唯一进程入口 `atlas_worker.self_index`：共享协议模块不造版本号（PY-7）。
# 原先 Python 自造的 `atlas.self_index/1` 已退役——`atlas component index` 用的就是注册 kind
# `component_index`，同一个东西不该有两个契约名。
