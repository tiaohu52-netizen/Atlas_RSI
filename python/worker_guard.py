"""Worker 入口级守卫：协议版本校验与依赖缺失的结构化异常。"""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from worker_protocol import MAX_ROW_ERRORS, OP_MODULE_PREFIX, adapt_stream_row, bundle_to_protocol, digest_json, emit, encode_value, error_line, load_op_module, now, operation_index, plain_bundle, schema_id, worker_ops, wire_value, worker_protocol_version

class ProtocolVersionError(ValueError):
    """请求声明的线格式版本不受支持。"""

def require_supported_version(req: Dict[str, Any]) -> None:
    """请求可以缺省 version（调用方未声明），但声明了就必须是当前版本。"""
    declared = req.get("version")
    current = worker_protocol_version()
    if declared is not None and declared != current:
        raise ProtocolVersionError(
            "worker 只支持 version %s，请求声明了 %r" % (current, declared))

# --------------------------------------------------------------------------- 依赖缺失（是数据，不是沉默）
class MissingDependency(RuntimeError):
    """重依赖在这台机器上不可用：原因与修法一起进 error 行，不静默降级、不假装跑得动。"""

    def __init__(self, cause: ModuleNotFoundError) -> None:
        super().__init__(str(cause))
        self.where = "worker / import"
        self.hint = f"在该 Worker 的 Python 环境中提供缺少的模块 {cause.name or str(cause)}"
