"""atlas_runtime.commands.corpus_inputs -- **数据装载**（章级语料 ⇒ 模型自己的 token 序列）

这里只有「把语料读进来、切成 batch、给内容指纹」这一件事：
不训练、不选目标、不算指标、不判好坏。

**为什么存在**：``commands/train_lora.py`` / ``commands/train_selfdirect.py`` /
``commands/train_observed.py`` 原先各自把这几份装载代码写了一遍，而训练循环
按设计 §3.2 PY-3 已经移出 ``atlas_runtime``（见 ``external/executors/`` 与
``work/ir_python_standard_20261101/retired/MANIFEST.md``）。装载层留在核心之外、
命令之内，是唯一还合法的那一半。

两个 batch 语义（**都保留，名字不同**，因为它们的历史数字口径不同）：
  * :func:`build_batches` —— 章内切段 + **尾巴拼流再切**（原 ``train_lora`` 口径，
    短章语料（问答/翻译）也能出 batch）；
  * :func:`build_batches_within_chapters` —— **跨章不接**，只取章内整段（原
    ``train_selfdirect`` / ``flow`` 口径）。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

# 仓库根由这个文件自己的位置决定（不在源码里写死某台机器的绝对路径）
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def path_of(spec: str) -> str:
    """模型 spec ⇒ 可装载的位置 —— **由注册表判定**，本模块不认任何前缀。

    没有适配器认领 ⇒ 抛 ``NoAdapterClaims``（里面带着查过的适配器与认领条件）；
    **不做「就当它是路径」这种兜底**（ATLAS.md §1.4：前缀散进入口当格式闸门是禁止形态）。
    """
    from atlas_runtime import adapters as AD
    return AD.adapter_for(spec).require().location


def load_chapters(path: str, tok, max_chapters: int, min_len: int) -> List[List[int]]:
    """读**章级文本**并用**模型自己的 tokenizer** 分词。

    为什么是文本不是 token：**token 空间是模型特定的** ⇒
    语料作为通用资产存文本，分词是模型侧的事。不是字符串的章直接跳过（记录在条数里）。
    """
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    chapters = data.get("chapters") if isinstance(data, dict) else data
    out: List[List[int]] = []
    for ch in chapters[:max_chapters]:
        if not isinstance(ch, str):
            continue
        ids = tok(ch, add_special_tokens=False)["input_ids"]
        if len(ids) >= min_len:
            out.append(ids)
    return out


def build_chunks(chapters: Sequence[Sequence[int]], seq_len: int) -> List[List[int]]:
    """章内切定长片段（跨章不接）。"""
    chunks: List[List[int]] = []
    for ch in chapters:
        for i in range(0, len(ch) - seq_len + 1, seq_len):
            chunks.append(ch[i:i + seq_len])
    return chunks


def pack_chunks(chunks: Sequence[Sequence[int]], batch: int, seed: int) -> List[List[List[int]]]:
    """确定性打 batch（``seed`` 决定排列；同 seed 同结果）。"""
    import numpy as np
    if not chunks:
        return []
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(chunks))
    out: List[List[List[int]]] = []
    for i in range(0, len(idx) - batch + 1, batch):
        out.append([list(chunks[j]) for j in idx[i:i + batch]])
    return out


def build_batches_within_chapters(chapters: Sequence[Sequence[int]], seq_len: int,
                                  batch: int, seed: int = 0) -> List[List[List[int]]]:
    """**章内整段** ⇒ batch（跨章不接；原 train_selfdirect / flow 口径）。"""
    return pack_chunks(build_chunks(chapters, seq_len), batch, seed)


def build_batches(chapters: Sequence[Sequence[int]], seq_len: int, batch: int,
                  seed: int = 0, eos_id: Optional[int] = None) -> List[List[List[int]]]:
    """章内切段 + 剩余尾巴拼成连续流再切 ⇒ batch（原 train_lora 口径）。

    为什么要接尾巴：短章语料（问答 / 翻译 / 摘要）每章都不足 ``seq_len``，
    只取整段会一个 batch 都产不出来。``eos_id`` 是分隔符（由调用方从模型自己的
    tokenizer 给）；不给就不插分隔符，但仍然接流 —— 这是**口径参数**，不是兜底。
    """
    chunks: List[List[int]] = []
    leftovers: List[List[int]] = []
    for ch in chapters:
        n = len(ch) // seq_len
        for i in range(n):
            chunks.append(list(ch[i * seq_len:(i + 1) * seq_len]))
        leftovers.append(list(ch[n * seq_len:]))
    stream: List[int] = []
    for ch in leftovers:
        if not ch:
            continue
        stream.extend(ch)
        if eos_id is not None:
            stream.append(eos_id)
    for i in range(0, len(stream) - seq_len + 1, seq_len):
        chunks.append(stream[i:i + seq_len])
    return pack_chunks(chunks, batch, seed)


def corpus_fingerprint(path: str) -> str:
    """语料内容指纹：换数据必须被识别，不能静默沿用旧包络/旧读数。"""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def dump_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)


def chapter_split(chapters: List[List[int]], n_holdout: int) -> Dict[str, List[List[int]]]:
    """留出切分：末尾 ``n_holdout`` 章是泛化口径，其余是训练口径。"""
    holdout = chapters[-n_holdout:] if n_holdout else []
    train = chapters[:-n_holdout] if n_holdout else chapters
    return {"train": train, "holdout": holdout}
