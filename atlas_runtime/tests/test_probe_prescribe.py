#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_prescribe 自检：合成语料 + distilgpt2（CPU）跑通完整测量口径。

覆盖点：
  P1 产物齐全：probe JSON + token 流都存在，字段/数值合法；
  P2 流格式：magic/章数/vocab/每章长度与 JSON 一致；
  P3 口径对齐：holdout_hits 长度 == eval.n_tokens（Rust 按章切分的前提）；
  P4 低秩读数在 [0,1]（rank_energy 是能量占比，越界说明 SVD/归一化写错）；
  P5 所有数值有限（JSON 不允许 NaN/Inf）。
"""
import json
import math
import os
import struct
import sys

import pytest

torch = pytest.importorskip("torch")

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PKG_PARENT)

from atlas_runtime import paths                                          # noqa: E402
from atlas_runtime.commands import probe_prescribe                       # noqa: E402


def _local_model(name):
    """本地 HF 权重目录：在 ``paths.models_dir()``（``ATLAS_MODELS_DIR`` 可覆盖）下找 ``name``。

    解析不到（缺 handover / 缺覆盖）返回 None ⇒ 用例 skip；不写死任何账户路径。
    """
    try:
        root = paths.models_dir()
    except paths.MissingArtifact:
        return None
    cand = root / name
    return cand if cand.is_dir() else None


MODEL = _local_model("distilgpt2")

# 10 章合成语料：40~80 **字符**，中文在 GPT-2 byte-level BPE 下每字约 2~3 token
# ⇒ 每章 ≥16 token（实际 ~90+），能通过 load_corpus 的 min_len=32 过滤。
_BASE = ("模型侧的测量需要逐层梯度信噪比与低秩子空间可达性，"
         "这些都是训练前筛选的关键读数，必须由真实底座给出，"
         "随机子空间则提供零假设对照，避免把噪声当成结构。")

CHAPTERS = [_BASE[: 40 + (i * 3) % 41] for i in range(10)]


def _make_corpus(tmp_path):
    path = tmp_path / "corpus_synth_chapters.json"
    path.write_text(json.dumps({"chapters": CHAPTERS, "meta": {"name": "synth"}},
                               ensure_ascii=False), encoding="utf-8")
    return str(path)


def _walk_numbers(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk_numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_numbers(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield obj


def _read_stream(path):
    with open(path, "rb") as fh:
        magic = fh.read(10)
        n_ch, vocab = struct.unpack("<II", fh.read(8))
        chapters = []
        for _ in range(n_ch):
            (n,) = struct.unpack("<I", fh.read(4))
            chapters.append(list(struct.unpack("<%dI" % n, fh.read(4 * n))))
    return magic, n_ch, vocab, chapters


def test_probe_prescribe_end_to_end(tmp_path):
    if MODEL is None:
        pytest.skip("缺少 distilgpt2 权重：设 ATLAS_MODELS_DIR 指向本地权重根（其下有 distilgpt2/）")
    torch.set_num_threads(1)          # 小算子别被 128 线程同步拖慢

    out = tmp_path / "probes" / "synth.probe.json"
    stream = tmp_path / "streams" / "synth.bin"
    rc = probe_prescribe.main([
        "--model", "hf:" + str(MODEL),
        "--corpus", _make_corpus(tmp_path),
        "--corpus-id", "synth_chapters",
        "--out", str(out),
        "--stream-out", str(stream),
        "--seq-len", "32",
        "--train-chapters", "8",
        "--holdout-chapters", "2",
        "--grad-batches", "2",
        "--rank", "4",
        "--null-seeds", "2",
        "--batch", "2",
        "--seed", "0",
        "--device", "cpu",
    ])
    assert rc == 0
    assert out.is_file() and stream.is_file()

    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == "atlas.probe/1"
    assert data["corpus"]["id"] == "synth_chapters"
    assert data["corpus"]["n_chapters"] == 10
    assert data["corpus"]["stream"] == str(stream)
    assert data["corpus"]["fingerprint"].startswith("sha256:")
    assert data["model"]["declaration_hash"].startswith("sha256:")
    assert data["model"]["family"] == "gpt2"
    energy = data["gradient"]["role_energy"]
    assert energy["attention-like"] > 0
    assert energy["mlp-like"] > 0
    assert energy["embed-like"] > 0
    assert data["model"]["targetable_roles"] == ["attention-like", "mlp-like", "moe-expert"]
    assert data["tokenizer"]["eos_id"] == 50256

    magic, n_ch, vocab, chapters = _read_stream(str(stream))
    assert magic == b"ATLSTREAM1"
    assert n_ch == data["corpus"]["n_chapters"] == len(chapters) == 10
    assert vocab == data["model"]["vocab_size"] == 50257
    assert all(len(ch) <= data["corpus"]["seq_len"] for ch in chapters)
    assert data["corpus"]["train_tokens"] == sum(len(c) for c in chapters[:-2])
    assert data["corpus"]["holdout_tokens"] == sum(len(c) for c in chapters[-2:])

    ev = data["eval"]
    assert len(ev["holdout_hits"]) == ev["n_tokens"]
    assert ev["n_tokens"] == sum(p["n_tokens"] for p in ev["per_chapter"])
    assert len(ev["per_chapter"]) == 2
    assert set(ev["holdout_hits"]) <= {"0", "1"}
    rows = ev["holdout_hits_at_k"]
    assert len(rows) == 8, "默认 --topk 8 必须落盘"
    assert rows[0] == ev["holdout_hits"]
    for row in rows:
        assert len(row) == ev["n_tokens"]
        assert set(row) <= {"0", "1"}
    for prev, cur in zip(rows, rows[1:]):
        assert all(p == "0" or c == "1" for p, c in zip(prev, cur)), \
            "累积 top-k 命中必须单调不减"

    grad = data["gradient"]
    assert grad["n_batches"] == 2
    assert grad["modules"], "distilgpt2 应至少测到 Conv1D/Linear 目标模块"
    for m in grad["modules"]:
        assert 0.0 <= m["rank_energy"] <= 1.0
        assert 0.0 <= m["null_energy"] <= 1.0
        assert m["grad_norm"] >= 0.0
        assert m["target"] is True
    for layer in grad["layers"]:
        assert layer["grad_norm"] >= 0.0 and layer["snr"] >= 0.0
    assert grad["linearized_gain"]["value"] >= 0.0
    assert grad["full_gain"]["value"] >= 0.0
    assert grad["full_gain"]["interval"][0] <= grad["full_gain"]["interval"][1]
    assert grad["null_gain"]["value"] >= 0.0

    for v in _walk_numbers(data):
        assert math.isfinite(float(v)), "JSON 出现非有限数值：%r" % (v,)
