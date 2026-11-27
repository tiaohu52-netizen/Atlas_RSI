#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prescribe_io.py -- probe_prescribe 的**纯 IO / 统计小工具**（仍属模型侧测量）

拆出来的原因：命令文件要保持在可读规模；这里放的都是与模型无关的确定性工具：
  * token 流二进制写入（Rust 侧解析格式的唯一真源）与文件 sha256；
  * 章级字符数（decode 口径）；
  * JSON 有限值守卫（NaN/Inf 一律写 0 并告警，绝不产出非法 JSON）。
"""
from __future__ import annotations

import hashlib
import math
import os
import struct
import sys
from datetime import datetime
from typing import Any, List, Sequence


MAGIC = b"ATLSTREAM1"
BOOTSTRAP_SEED = 0x41544C41


def now_iso() -> str:
    """本地时区的 ISO 时间（带 +08:00）。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def finite(x: Any, what: str = "") -> float:
    """JSON 只允许有限值：NaN/Inf 写 0 并在 stderr 警告。"""
    v = float(x)
    if not math.isfinite(v):
        print("[warn] %s 非有限（%r）⇒ 写 0" % (what or "数值", v), file=sys.stderr)
        return 0.0
    return v


def sha256_file(path: str) -> str:
    """整个文件字节的 sha256（小写 hex）——语料指纹与流指纹同口径。"""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_stream(path: str, chapters: List[List[int]], vocab_size: int) -> str:
    """写 token 流并返回文件 sha256。

    格式（Rust 已按此解析）：
      magic 10B ``ATLSTREAM1`` / u32 LE 章数 / u32 LE vocab /
      每章 u32 LE 长度 n + n 个 u32 LE token id。
    为什么用定长二进制：Rust 侧要按章切片做逐 token 统计，JSON 存 token 既大又慢。
    """
    import numpy as np
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<II", len(chapters), int(vocab_size)))
        for ids in chapters:
            fh.write(struct.pack("<I", len(ids)))
            if ids:
                fh.write(np.asarray(ids, dtype="<u4").tobytes())
    return sha256_file(path)


def chars_of(tok, ids: Sequence[int]) -> int:
    """截断 token 解码后的字符数（章级字符口径，用于 tokens_per_char）。"""
    return len(tok.decode(list(ids), skip_special_tokens=True))


def read_stream(path: str):
    """读 ``ATLSTREAM1`` 流，返回 ``(chapters, vocab_size, sha256)``。

    训练侧用它对齐 probe/ideal_traj 的同一份 token 切分；格式与
    :func:`write_stream` 严格互逆。只做结构校验，不做模型语义判断。
    """
    with open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) < 18 or raw[:10] != MAGIC:
        raise ValueError("流文件 magic 不是 ATLSTREAM1：%s" % path)
    n_chapters, vocab_size = struct.unpack("<II", raw[10:18])
    offset = 18
    chapters: List[List[int]] = []
    for _ in range(n_chapters):
        if offset + 4 > len(raw):
            raise ValueError("流文件在章长度处截断")
        size = struct.unpack("<I", raw[offset:offset + 4])[0]
        offset += 4
        if offset + 4 * size > len(raw):
            raise ValueError("流文件在章内容处截断")
        chapters.append(list(struct.unpack("<%dI" % size,
                                           raw[offset:offset + 4 * size])))
        offset += 4 * size
    if offset != len(raw):
        raise ValueError("流文件尾部多出 %d 字节" % (len(raw) - offset))
    return chapters, int(vocab_size), sha256_file(path)
