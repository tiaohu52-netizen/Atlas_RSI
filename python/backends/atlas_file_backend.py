#!/usr/bin/env python3
"""atlas-file-backend：一个最小后端实现（只用 Python 标准库）。

它演示 `atlas.backend/1` 的能力声明与 exec 协议，而不是 Atlas 的内部实现。
**它不是进程入口**（PY-8）：请求由唯一入口 ``python/atlas_worker.py`` 读入，
经 ``worker_op_backend`` 按本模块声明的 quantity 找到这里；调起路径只有
``atlas backend run``（Rust 侧 exec 传输按 manifest 的 ``transport.command`` 起 worker）。

结果信封（identity 回显、provenance、schema id）由 worker 的统一路径负责，
这里只回答「这个量我能不能算、算出来是多少」。算不出就报
``missing`` / ``needs_backend`` / ``error``，不补 0（PY-6）。
同一协议可以用任何语言实现；Atlas 不依赖这个文件，也不把它当作默认后端。
"""
import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple


def require_uri(obj: Any, what: str) -> Path:
    uri = (obj or {}).get("uri")
    if not uri:
        raise ValueError(f"{what} 没有 uri；该后端按 uri 读取真实文件")
    return Path(uri)


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise ValueError(f"`{path}` 不是可读文件")
    return path


def files_with_suffix(path: Path, suffix: str) -> List[Path]:
    if path.is_file():
        if path.suffix != suffix:
            raise ValueError(f"`{path}` 不是 {suffix} 文件")
        return [path]
    if path.is_dir():
        files = sorted(path.glob(f"*{suffix}"))
        if files:
            return files
        raise ValueError(f"`{path}` 下没有 {suffix} 文件")
    raise ValueError(f"`{path}` 不存在")


def count_lines(path):
    newlines = 0
    last = b""
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            newlines += chunk.count(b"\n")
            last = chunk[-1:]
    return newlines + (1 if last and last != b"\n" else 0)


def count_utf8_chars(path):
    # Decode strictly so malformed input remains an error, never a guessed value.
    return len(path.read_text(encoding="utf-8"))


def count_distinct_lines(path):
    # Match the internal handler: split only on LF and preserve line contents.
    data = path.read_bytes()
    if not data:
        return 0
    lines = data.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    return len(set(line.decode("utf-8") for line in lines))


def safetensors_header(path: Path) -> Dict[str, Tuple[str, List[int], int, int]]:
    """safetensors 头部 ⇒ ``{tensor 名: (dtype, shape, 起始字节, 结束字节)``。

    dtype 的**字节宽度不写死成一张表**（那张表既是手抄的第二份口径，也是 PY-4 意义上的
    名字表）：每个元素占几字节由头部自己声明的 ``data_offsets`` 与 shape 核对出来。
    """
    with path.open("rb") as handle:
        head = handle.read(8)
        if len(head) != 8:
            raise ValueError(f"`{path}` 太短，不是 safetensors")
        (length,) = struct.unpack("<Q", head)
        header = json.loads(handle.read(length))
    if not isinstance(header, dict):
        raise ValueError(f"`{path}` 的 safetensors 头部不是对象")
    out: Dict[str, Tuple[str, List[int], int, int]] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"`{path}` 的 tensor `{name}` 头部不是对象")
        dtype = str(info.get("dtype") or "")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if not dtype.strip():
            raise ValueError(f"`{path}` 的 tensor `{name}` 缺 dtype（声明里没有就不猜）")
        if not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"`{path}` 的 tensor `{name}` 缺 shape 或 data_offsets")
        out[name] = (dtype, [int(v) for v in shape], int(offsets[0]), int(offsets[1]))
    return out


def tensor_numel(shape: List[int]) -> int:
    """元素数 = 各维之积（空 shape 是标量 ⇒ 1 个元素）。"""
    count = 1
    for dim in shape:
        count *= int(dim)
    return count


def safetensors_numel(path: Path) -> int:
    """一个 safetensors 文件里的元素总数；头部自相矛盾就是错误，不是 0。

    校验用**容器自己给的事实**：``data_offsets`` 的区间非负、且能整除元素数
    （否则「每个元素的字节数」不是整数 ⇒ 头部不可信）。
    """
    total = 0
    for name, (dtype, shape, lo, hi) in safetensors_header(path).items():
        if lo < 0 or hi < lo:
            raise ValueError(f"`{path}` 的 tensor `{name}` data_offsets 非法：[{lo}, {hi})")
        count = tensor_numel(shape)
        span = hi - lo
        if count and span % count:
            raise ValueError(
                f"`{path}` 的 tensor `{name}` 声明 dtype `{dtype}`、shape {shape}"
                f"（{count} 个元素）却只占 {span} 字节：每个元素的字节数不是整数")
        total += count
    return total


# --------------------------------------------------------------------------- 能力实现
def corpus_bytes(request: Dict[str, Any]) -> Dict[str, Any]:
    path = require_file(require_uri(request.get("corpus"), "corpus"))
    return {"status": "ok", "value": path.stat().st_size, "unit": "count"}


def corpus_line_count(request: Dict[str, Any]) -> Dict[str, Any]:
    path = require_file(require_uri(request.get("corpus"), "corpus"))
    return {"status": "ok", "value": count_lines(path), "unit": "count"}


def corpus_utf8_chars(request: Dict[str, Any]) -> Dict[str, Any]:
    path = require_file(require_uri(request.get("corpus"), "corpus"))
    return {"status": "ok", "value": count_utf8_chars(path), "unit": "count"}


def corpus_distinct_lines(request: Dict[str, Any]) -> Dict[str, Any]:
    path = require_file(require_uri(request.get("corpus"), "corpus"))
    return {"status": "ok", "value": count_distinct_lines(path), "unit": "count"}


#: 参数面只从 safetensors 统计；别的格式如实说缺什么（不猜格式）。
PARAMETER_FORMAT = "safetensors"
ARTIFACT_SUFFIX = ".safetensors"


def _model_format(request: Dict[str, Any], want: str) -> Tuple[bool, str]:
    got = str((request.get("model") or {}).get("format") or "")
    if got != want:
        return False, "本后端只从 %s 统计，收到 format=%r" % (want, got or "（空）")
    return True, ""


def model_parameter_count(request: Dict[str, Any]) -> Dict[str, Any]:
    matches, reason = _model_format(request, PARAMETER_FORMAT)
    if not matches:
        return {"status": "missing", "reason": reason}
    path = require_uri(request.get("model"), "model")
    files = files_with_suffix(path, ARTIFACT_SUFFIX)
    return {"status": "ok", "value": sum(safetensors_numel(item) for item in files),
            "unit": "count", "meta": {"files": [str(item) for item in files]}}


def model_artifact_bytes(request: Dict[str, Any]) -> Dict[str, Any]:
    matches, reason = _model_format(request, PARAMETER_FORMAT)
    if not matches:
        return {"status": "missing", "reason": reason}
    path = require_uri(request.get("model"), "model")
    files = files_with_suffix(path, ARTIFACT_SUFFIX)
    return {"status": "ok", "value": sum(item.stat().st_size for item in files),
            "unit": "count", "meta": {"files": [str(item) for item in files]}}


#: 量名 ⇒ 实现。**由实现自己声明**一次；入口（``worker_op_backend``）里没有量名表（PY-4）。
#: 与 manifest（``backends/python-file.json``）的 capabilities 一一对应，
#: 由 ``atlas_runtime/tests/test_backend_capabilities.py`` 钉住不漂移。
CAPABILITIES = (
    ("corpus.utf8_bytes", corpus_bytes),
    ("corpus.line_count", corpus_line_count),
    ("corpus.utf8_chars", corpus_utf8_chars),
    ("corpus.distinct_lines", corpus_distinct_lines),
    ("model.parameter_count", model_parameter_count),
    ("model.artifact_bytes", model_artifact_bytes),
)


def declare(handlers) -> None:
    """把本后端实现的量登记进 worker 的能力注册表。"""
    for quantity, implementation in CAPABILITIES:
        handlers.register(quantity, implementation, source="python-file")

