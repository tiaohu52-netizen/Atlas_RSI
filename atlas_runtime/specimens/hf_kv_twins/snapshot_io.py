"""Immutable snapshot records and counted, unbuffered safetensors reads.

Byte counts are bytes returned to the application, NOT drive I/O, RSS or a
cold-cache benchmark. Partial reads do not claim to have rehashed the file.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import struct
import time
from pathlib import Path

from .layout import integer


def load_json(path):
    return json.loads(Path(path).read_bytes())


def new_json(path, doc):
    with Path(path).open("x", encoding="utf-8") as out:
        json.dump(doc, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def sha(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as src:
        h = hashlib.sha256()
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
        return "sha256:" + h.hexdigest()


def _header(src, size):
    length = src.read(8)
    if len(length) != 8:
        raise ValueError("truncated safetensors length")
    n, = struct.unpack("<Q", length)
    if not 0 < n <= size - 8:
        raise ValueError("invalid safetensors header length")
    raw = src.read(n)
    index = json.loads(raw)
    index.pop("__metadata__", None)
    return length + raw, index


def weight_identity(path):
    with path.open("rb", buffering=0) as src:
        st = os.fstat(src.fileno())
        header, _ = _header(src, st.st_size)
    return {"model_digest": file_sha(path), "header_digest": sha(header),
            "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _span(index, query, data_start, size):
    name = query["tensor"]
    tensor = index[name]
    begin, end = tensor["data_offsets"]
    shape = tensor["shape"]
    n = math.prod(shape)
    if not 0 <= begin <= end <= size - data_start or n <= 0 or (end - begin) % n:
        raise ValueError(f"needs_backend: invalid or sub-byte packed tensor {name}")
    width = (end - begin) // n
    if query["view"] == "slice":
        lo = integer(query.get("start"), "inclusive flat start", upper=n)
        hi = integer(query.get("stop"), "exclusive flat stop", lo + 1, n + 1)
    else:
        lo, hi = 0, n
    offset = data_start + begin + lo * width
    return offset, (hi - lo) * width, {"tensor": name, "dtype": tensor["dtype"], "shape": shape,
                                      "flat_interval": [lo, hi], "file_offset": offset}


def read_snapshot(path, identity, query):
    view = query["view"]
    if view not in ("index", "slice", "tensor", "full"):
        raise ValueError(f"needs_backend: unsupported snapshot view {view!r}")
    started = time.perf_counter_ns()
    with path.open("rb", buffering=0) as src:
        st = os.fstat(src.fileno())
        header, index = _header(src, st.st_size)
        if ((st.st_size, st.st_mtime_ns) != (identity["size"], identity["mtime_ns"]) or
                sha(header) != identity["header_digest"]):
            raise ValueError("snapshot identity changed since prepare")
        result = {"view": view, "path": str(path), "model_digest": identity["model_digest"],
                  "identity_basis": "prepare SHA-256; current size, mtime_ns and header verified",
                  "os_cache": "uncontrolled", "cost_scope": "unbuffered checkpoint bytes returned to Python"}
        offset, want = 0, 0
        if view == "index":
            data = header
            result["index"] = index
            payload_bytes = 0
        elif view == "full":
            data = header + src.read()
            payload_bytes = len(data) - len(header)
            if sha(data) != identity["model_digest"]:
                raise ValueError("full weight SHA-256 mismatch")
        else:
            offset, want, address = _span(index, query, len(header), st.st_size)
            src.seek(offset)
            data = src.read(want)
            if len(data) != want:
                raise ValueError("truncated weight slice")
            result.update(address)
            payload_bytes = len(data)
        result.update(value_digest=sha(data), header_bytes=len(header), payload_bytes=payload_bytes,
                      read_bytes=len(header) + payload_bytes, elapsed_ns=time.perf_counter_ns() - started,
                      full_digest_checked=view == "full")
        if query.get("return_bytes") is True:
            result["data_base64"] = base64.b64encode(data).decode("ascii")
        if query.get("explicit_control") is True:
            before = time.perf_counter_ns()
            src.seek(0)
            explicit = src.read()
            if sha(explicit) != identity["model_digest"]:
                raise ValueError("explicit control: full weight SHA-256 mismatch")
            decoder = 'full file bytes'
            if view == 'full':
                expected = explicit
            elif view == 'index':
                expected = explicit[:len(header)]
            else:
                # On the HF backend use a second implementation to recover the
                # named tensor, not the offset selected by the range reader.
                try:
                    from safetensors import deserialize
                except ImportError:  # stdlib-only file read (not an independent decoder)
                    expected = explicit[offset:offset + want]
                    decoder = 'full file read, same byte address'
                else:
                    item = dict(deserialize(explicit))[query['tensor']]
                    width = len(item['data']) // math.prod(item['shape'])
                    start, stop = result['flat_interval']
                    expected = item['data'][start * width:stop * width]
                    decoder = 'safetensors.deserialize full file, then named tensor'
            result["explicit_control"] = {"read_bytes": len(explicit), "same_bytes": data == expected,
                                          "decoder": decoder, "value_digest": sha(expected),
                                          "full_digest_checked": True, "elapsed_ns": time.perf_counter_ns() - before}
        if os.fstat(src.fileno()).st_mtime_ns != st.st_mtime_ns:
            raise ValueError("snapshot changed while reading")
    return result
