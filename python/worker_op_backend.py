"""worker_op_backend -- ``atlas.backend_request/1`` 经**唯一** Python 进程入口执行。

**为什么要有这个模块**（设计 §3.2 PY-8 / §3.1 执行后端）：PY-8 只允许一个 Python 进程入口，
就是 worker。`atlas.backend/1` 的 exec 传输原来是「每个后端一条 `python3 <后端>.py`」
⇒ 三个第二入口。现在 manifest 的 ``transport.command`` 指向 ``python/atlas_worker.py``：
worker 认出这是一条 backend 请求（**结构判定**：有 ``quantity``、没有 ``op``），
就按下面的路径执行并把一条 ``atlas.backend_result/1`` 写到 stdout。
调起路径只有 ``atlas backend run``（Rust 侧 exec 传输），没有第二个 argparse。

**能力怎么找到实现**（PY-4：不在入口写量名表）：每个后端实现模块
（``python/backends/*_backend.py``）在 ``declare(handlers)`` 里登记它实现的量名 ⇒
本模块只有一个通用注册表。请求里的量没被任何模块声明 ⇒ ``needs_backend``，
并说明已声明的有哪些；不猜实现、不返回 0（PY-6）。

**exec 协议的形状**（PROTOCOL §5）：stdout **只**一条 JSON 文档，日志走 stderr，
所以 ``is_backend_request`` 命中的行在 ``atlas_worker.main`` 里走 ``emit`` 直发
（不套 NDJSON 的 stream 引用，否则 stdout 不再是单个契约文档）。
"""
from __future__ import annotations

operation_description = "经唯一 Python 进程入口执行已注册后端（atlas.backend_request/1）。"
operation_when_not = "后端未注册时先注册后端，不要绕过注册表直接调用。"

operation_entry = "backend"
operation_port_gap = "The backend transport emits its own result envelope directly; quantity handlers supply the payload and effects."
operation_goals = [
   "把后端请求分派到已登记该量名的实现", "执行后端实现并返回带出处的 backend_result",
   "dispatch a backend request to its registered quantity handler",
   "backend result envelope with adapter provenance", "后端量名分派"]

import importlib
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

#: exec 传输由 Atlas 注入的身份环境变量（PROTOCOL §5）。
BACKEND_ID_ENV = "ATLAS_BACKEND_ID"
BACKEND_KIND_ENV = "ATLAS_BACKEND_KIND"
BACKEND_TRANSPORT_ENV = "ATLAS_BACKEND_TRANSPORT"

#: 后端实现模块放在 worker 同级目录下的这个包里，文件名以这个后缀结尾。
BACKEND_PACKAGE_DIRNAME = "backends"
BACKEND_MODULE_SUFFIX = "_backend"
#: 实现模块提供这个函数 ⇒ 它就是一个登记式后端；没有它的是「包一层外部可执行文件」
#: 形态的后端（它自己就是外部可执行文件，不在本入口的能力表里）。
DECLARE_ATTRIBUTE = "declare"

#: 契约 id 的唯一来源是生成的登记表（PY-7），这里不写字面量。
RESULT_KIND = "backend_result"

#: backend 请求 ⇒ 这些实现字段；缺 quantity 就不是 backend 请求。
QUANTITY_FIELD = "quantity"
OP_FIELD = "op"


class AmbiguousCapability(ValueError):
    """两个后端实现模块声明了同一个量 —— 同一份口径不该有两个实现。"""


class HandlerRegistry:
    """量名 ⇒ 处理函数 的注册表（由实现模块自己登记，入口不复制名单）。"""

    def __init__(self) -> None:
        self._handlers: Dict[str, Tuple[Callable[[Dict[str, Any]], Dict[str, Any]], str]] = {}

    def register(self, quantity: str, handler: Callable[[Dict[str, Any]], Dict[str, Any]],
                 *, source: str = "") -> None:
        text = str(quantity or "").strip()
        if not text:
            raise ValueError("后端能力必须声明非空 quantity（没有量名的实现不可寻址）")
        if not callable(handler):
            raise ValueError("quantity %r 的处理函数不可调用" % text)
        if text in self._handlers:
            raise AmbiguousCapability(
                "quantity %r 被 %s 和 %s 同时声明；请拆成两个量名或删掉一个实现"
                % (text, self._handlers[text][1], source or handler_module(handler)))
        self._handlers[text] = (handler, source or handler_module(handler))

    def lookup(self, quantity: str):
        return self._handlers.get(str(quantity or "").strip())

    def declared(self) -> Dict[str, str]:
        return {quantity: source for quantity, (handler, source) in self._handlers.items()}


def handler_module(handler: Callable) -> str:
    return getattr(handler, "__module__", "") or "?"


# ---------------------------------------------------------------- 请求识别（结构判定）
def is_backend_request(req: Any) -> bool:
    """有 ``quantity`` 而没有 ``op`` ⇒ 一条 backend 请求（不看名字表、不比字面量）。"""
    if not isinstance(req, dict):
        return False
    if str(req.get(QUANTITY_FIELD) or "").strip() == "":
        return False
    return str(req.get(OP_FIELD) or "").strip() == ""


def backend_id(req: Dict[str, Any]) -> str:
    """后端 id：请求显式给 > Atlas 注入的环境变量。给不出就留空，由结果校验点名。"""
    text = str(req.get("backend") or "").strip()
    if text:
        return text
    return os.environ.get(BACKEND_ID_ENV, "").strip()


# ---------------------------------------------------------------- 实现模块的发现
_BACKEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), BACKEND_PACKAGE_DIRNAME)

_registry: Optional[HandlerRegistry] = None
_load_errors: List[str] = []


def backend_module_names() -> List[str]:
    """目录里的后端实现模块名（结构发现：文件名即模块名，不写名单）。"""
    try:
        entries = os.listdir(_BACKEND_DIR)
    except OSError as exc:
        _load_errors.append("后端目录不可读：%s（%s）" % (_BACKEND_DIR, exc))
        return []
    names = []
    for entry in sorted(entries):
        if not entry.endswith(".py") or entry.startswith("_"):
            continue
        stem = entry[: -len(".py")]
        if not stem.endswith(BACKEND_MODULE_SUFFIX):
            continue
        names.append(stem)
    return names


def load_backend_module(name: str):
    """按模块名导入一个后端实现；失败原因记下来（不静默跳过）。"""
    if _BACKEND_DIR not in sys.path:
        sys.path.insert(0, _BACKEND_DIR)
    try:
        return importlib.import_module(name)
    except Exception as exc:  # 缺依赖也是事实，必须能在结果里看到
        _load_errors.append("%s 导入失败：%s: %s" % (name, type(exc).__name__, exc))
        return None


def handlers() -> HandlerRegistry:
    """发现并登记所有后端实现的能力（每个模块自己声明它实现哪些量）。"""
    global _registry
    if _registry is not None:
        return _registry
    registry = HandlerRegistry()
    for name in backend_module_names():
        module = load_backend_module(name)
        if module is None:
            continue
        declare = getattr(module, DECLARE_ATTRIBUTE, None)
        if not callable(declare):
            continue          # 外部可执行文件的包装形态：不由本入口执行
        try:
            declare(registry)
        except AmbiguousCapability as exc:
            _load_errors.append(str(exc))
    _registry = registry
    return registry


def capability_problem(quantity: str) -> str:
    """没有任何实现声明这个量时说清楚：已声明的有什么、哪些模块没能加载。"""
    declared = sorted(handlers().declared())
    parts = ["本进程入口没有后端实现声明 quantity %r；已声明：%s"
             % (quantity, ", ".join(declared) if declared else "（无）")]
    if _load_errors:
        parts.append("导入失败的后端模块：" + " | ".join(_load_errors))
    return "；".join(parts)


# ---------------------------------------------------------------- 结果信封
def identity(request: Dict[str, Any]) -> Dict[str, Any]:
    corpus = request.get("corpus") or {}
    return {
        "backend": backend_id(request),
        "quantity": str(request.get(QUANTITY_FIELD) or ""),
        "pathway": str(request.get("pathway") or ""),
        "model": (request.get("model") or {}).get("id", ""),
        "corpus": corpus.get("id") if request.get("corpus") else None,
    }


def result(request: Dict[str, Any], *, status: str, value: Any = None, unit: Optional[str] = None,
           reason: Optional[str] = None, meta: Optional[Dict[str, Any]] = None,
           provenance_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """一条 ``atlas.backend_result/1``（identity 原样回显请求，PROTOCOL §5）。"""
    from worker_protocol import schema_id

    out: Dict[str, Any] = {
        "schema": schema_id(RESULT_KIND),
        "identity": identity(request),
        "status": status,
        "provenance": {
            "backend": backend_id(request),
            "backend_kind": os.environ.get(BACKEND_KIND_ENV, "python"),
            "transport": os.environ.get(BACKEND_TRANSPORT_ENV, "exec"),
            "meta": dict(provenance_meta or {}),
        },
        "meta": dict(meta or {}),
    }
    if status == "ok":
        out["value"] = value
        out["unit"] = unit
    else:
        out["reason"] = reason
    return out


def _failure_reason(exc: BaseException) -> str:
    return "%s: %s" % (type(exc).__name__, exc)


def op_backend(session: Any, request: Dict[str, Any]) -> List[Dict[str, Any]]:
    """一条 backend 请求 ⇒ **一条**结果行（exec 传输要求 stdout 是单个 JSON 文档）。"""
    del session                                        # 后端自己说读什么，worker 不装载模型
    quantity = str(request.get(QUANTITY_FIELD) or "")
    found = handlers().lookup(quantity)
    if found is None:
        return [result(request, status="needs_backend", reason=capability_problem(quantity))]
    handler, source = found
    provenance_meta = {"adapter": source, "transport_handler": "atlas_worker.op_backend"}
    try:
        produced = handler(request)
    except Exception as exc:                            # 任何失败都是数据，不是沉默
        return [result(request, status="error", reason=_failure_reason(exc),
                       provenance_meta=provenance_meta)]
    if not isinstance(produced, dict):
        return [result(request, status="error",
                       reason="后端实现 %s 没有返回结果对象，收到 %r"
                             % (source, type(produced).__name__),
                       provenance_meta=provenance_meta)]
    status = str(produced.get("status") or "error")
    if status == "ok":
        unit = produced.get("unit")
        if not unit:
            return [result(request, status="error",
                           reason="后端实现 %s 的 ok 结果缺 unit（PROTOCOL §5：ok 必须带单位）" % source,
                           provenance_meta=provenance_meta)]
    return [result(request, status=status,
                   value=produced.get("value"), unit=produced.get("unit"),
                   reason=produced.get("reason"), meta=produced.get("meta"),
                   provenance_meta={**provenance_meta,
                                    **{k: v for k, v in (produced.get("provenance_meta") or {}).items()}})]


def backend_response_line(request: Dict[str, Any]) -> Dict[str, Any]:
    """给 ``atlas_worker.main`` 用：一条请求 ⇒ 一条结果（异常也变结果行）。"""
    rows = op_backend(None, request)
    return rows[0]
