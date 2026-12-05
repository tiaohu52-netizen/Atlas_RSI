# -*- coding: utf-8 -*-
"""折叠 #5：层号解析失败必须记成具名缺口，不能吞掉后让 n_layers 停在 0。"""
from __future__ import annotations

import torch

from atlas_runtime import declaration


class _Attn(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4)
        self.k_proj = torch.nn.Linear(4, 4)
        self.v_proj = torch.nn.Linear(4, 4)
        self.o_proj = torch.nn.Linear(4, 4)


class _StageModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = torch.nn.ModuleDict(
            {"layers": torch.nn.ModuleDict(
                {"stage": torch.nn.ModuleDict({"attn": _Attn()})})})


def test_unparseable_layer_index_is_recorded_as_a_named_gap():
    manifest = declaration.declare(_StageModel())
    structure = manifest["structure"]
    assert structure["n_unmapped"] == len(structure["unmapped"])
    assert "encoder.layers.stage.attn" in structure["unmapped"]
    assert set(manifest["roles"]["attention-like"]) == {"encoder.layers.stage.attn"}
