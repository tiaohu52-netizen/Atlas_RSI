"""请求分派辅助：后端直发识别与 op 自诊断钩子（错误定位与修法）。"""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from worker_protocol import MAX_ROW_ERRORS, OP_MODULE_PREFIX, adapt_stream_row, bundle_to_protocol, digest_json, emit, encode_value, error_line, load_op_module, now, operation_index, plain_bundle, schema_id, worker_ops, wire_value, worker_protocol_version

def _backend_rows(req: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], bool]:
    """认出一条 backend 请求 ⇒ (单条结果行, 是否直发)。

    ``atlas.backend/1`` 的 exec 传输要求 stdout **只有一个 JSON 文档**，
    所以这条路径不套 NDJSON 的 stream 引用（见 `worker_op_backend`）。
    """
    from worker_op_backend import backend_response_line, is_backend_request

    if not is_backend_request(req):
        return [], False
    return [backend_response_line(req)], True

# --------------------------------------------------------------------------- 错误定位（归各 op 模块）
def _op_hook(req: Dict[str, Any], hook: str) -> Optional[Any]:
    """请 op 自己的模块回答它的诊断（模块不认识就返回 None）。"""
    op = str(req.get("op") or "")
    if not op:
        return None
    try:
        module = load_op_module(op)
    except Exception:
        return None
    found = getattr(module, hook, None)
    return found if callable(found) else None

def where_of(req: Dict[str, Any]) -> str:
    """错误发生在哪儿：**由那条 op 自己说**，入口只给通用形状（PROTOCOL §1.2）。"""
    told = _op_hook(req, "where_of")
    if told is not None:
        return str(told(req))
    op = str(req.get("op") or "?")
    return "%s / %s" % (op, req.get("model") or "?")

def hint_of(req: Dict[str, Any]) -> str:
    """怎么修：**由那条 op 自己说**（协议字段在它自己的模块里，不在入口复制一遍）。"""
    told = _op_hook(req, "hint_of")
    if told is not None:
        return str(told(req))
    return "按 PROTOCOL §1.1 检查请求字段"
