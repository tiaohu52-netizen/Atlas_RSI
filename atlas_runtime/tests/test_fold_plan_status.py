# -*- coding: utf-8 -*-
"""折叠 #1：观测计划项缺 `status` 不得折成 `ready`。

现场：`atlas_runtime/measure.py` 的 `run_plan` 用 `item.get("status") or "ready"`，
缺字段就执行并产出读数。`atlas.observation_plan/1` 的计划项以 `path` 标识；
带 `path` 却没有 `status` 的项是残缺计划项，不是就绪。
"""
from __future__ import annotations

import torch

from atlas_runtime.measure import run_plan


class _Tap(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tap = torch.nn.Identity()

    def forward(self, input_ids):
        return self.tap(torch.tensor([[[1.0], [2.0]]], dtype=torch.float32))


def _plan_item(**overrides):
    item = {"quantity": "q", "path": "attention-like:L", "pathway_id": "tap",
            "computes": "mean_abs", "unit": "scalar", "axis": [],
            "estimator": "atlas_runtime.measure", "scope": "n/a"}
    item.update(overrides)
    return item


def test_plan_item_without_status_is_missing_not_ready():
    values, missing = run_plan(_Tap(), torch.tensor([[0, 1]]), [_plan_item()])
    assert values == {}
    assert len(missing) == 1
    assert missing[0]["quantity"] == "q"
    assert "status" in missing[0]["reason"]


def test_minimal_direct_request_still_measures():
    item = {"pathway_id": "tap", "quantity": "q", "computes": "mean_abs"}
    values, missing = run_plan(_Tap(), torch.tensor([[0, 1]]), [item])
    assert missing == []
    assert values["q"]["tap"]["readings"]["activations"].tolist() == [[1.0], [2.0]]
