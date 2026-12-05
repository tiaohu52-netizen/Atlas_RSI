"""readout 探针的输出头诚实性（缺失不折叠）。

没有输出头的模型（典型：嵌入模型）**不能**做 next-token 观测：
把 last_hidden_state 当 logits 交出去是把「缺口」折成「读数」。
本文件钉住：没有输出头 ⇒ 具名拒绝（missing edge: output-head reaches readout）；
声明了输出头 ⇒ 照常出读数（不回退成拒绝）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas_runtime.adapters.base import MissingInput
from atlas_runtime.probes.base import Batch, ProbeContext
from atlas_runtime.probes.readout import ReadoutProbe


class _NoLogitsOutput:
    """没有 ``.logits`` 的前向输出：只有 last_hidden_state（嵌入模型的典型返回）。"""

    def __init__(self, hidden):
        self.last_hidden_state = hidden

    def __getitem__(self, index):
        return self.last_hidden_state


class _EmbeddingModel(nn.Module):
    """没有输出头：get_output_embeddings() 返回 None。"""

    def __init__(self, vocab=16, hidden=8):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)

    def forward(self, input_ids=None, **kw):
        return _NoLogitsOutput(self.embed(input_ids))

    def get_output_embeddings(self):
        return None


class _HeadModel(nn.Module):
    """声明了输出头，但前向返回的对象没有 ``.logits``（走 out[0] 分支）。"""

    def __init__(self, vocab=16, hidden=8):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids=None, **kw):
        return _NoLogitsOutput(self.head(self.embed(input_ids)))

    def get_output_embeddings(self):
        return self.head


def _batch():
    torch.manual_seed(0)
    ids = torch.randint(0, 16, (1, 6))
    return Batch(sample_id="s0", input_ids=ids, target_ids=torch.roll(ids, -1, dims=1),
                 seg_ids=None, seg_names=[], positions=None,
                 extra={"rowset": "synth", "scope": "n/a"})


def _ctx(model):
    return ProbeContext(model, {"roles": {}, "weight_hash": "stub"}, _batch(),
                        device="cpu", snapshot_id="snap", script="tests", model_hash="stub")


def test_readout_refuses_when_the_model_has_no_output_head():
    with pytest.raises(MissingInput) as excinfo:
        ReadoutProbe().collect(_ctx(_EmbeddingModel()))
    text = str(excinfo.value)
    assert "输出头" in text
    assert "missing edge: output-head reaches readout" in text


def test_readout_still_reads_when_the_model_declares_an_output_head():
    bundles = ReadoutProbe().collect(_ctx(_HeadModel()))
    assert bundles, "声明了输出头的模型必须照常出读数（拒绝只针对真缺口）"
