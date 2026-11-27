#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_intervention.py —— 轨道 A：切片语义 + 干预原语（纯 CPU，零模型）。"""
from __future__ import annotations

import os
import sys
import types

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, PKG_PARENT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime import intervention as IV      # noqa: E402
from atlas_runtime import tensor_capture as TC    # noqa: E402


class _Identity(torch.nn.Module):
    def forward(self, x):
        return x


class _Toy(torch.nn.Module):
    """最小可跑 run_intervention 的模型：loss = 激活和。"""

    def __init__(self):
        super().__init__()
        self.h = _Identity()

    def forward(self, input_ids=None, labels=None):
        x = self.h(input_ids.float())
        return types.SimpleNamespace(loss=x.sum())


def _spec(lo, hi, primitive="ablate", module="h", **kw):
    s = {"module": module, "slice": {"dim": [lo, hi]}, "primitive": primitive}
    s.update(kw)
    return s


# ------------------------------------------------------------------ T1 切片寻址
# 切片上的**数学**（l2 / rms / entropy …）不再是 Python 表达式语言（设计 PY-4）：
# 它现在是 IR 公式 `norm(x, axis)` / `slice_norm` / `entropy`，由 Rust 求值，
# 并在那里被测（crates/atlas-formula/tests/model_math.rs、src/tests/tensor.rs）。
# Python 侧仍然负责的是**地址**这一半：切哪一轴、越界、非法切片写法。

def test_slice_addresses_last_axis_after_to_2d():
    t = torch.arange(4 * 5 * 8, dtype=torch.float32).reshape(4, 5, 8)
    address = {"atom": "act", "module": "m", "slice": {"dim": [2, 5]}}
    lo, hi = IV._specific_slice({"module": "m", "slice": address["slice"]})
    got = np.asarray(TC.to_2d(t), dtype=np.float64)[:, lo:hi]
    # 折叠只改布局不改数值：前导维折成行，切片永远落在最后一维。
    manual = t.detach().cpu().numpy().astype(np.float64).reshape(-1, 8)[:, 2:5]
    assert got.shape == manual.shape == (20, 3)
    assert bool((got == manual).all())
    # 同一地址走真实读出路径 ⇒ 与直接折叠切片一致。
    via_address = TC.tensor_at({"act": {"m": t}}, address)
    assert bool((np.asarray(via_address, dtype=np.float64) == manual).all())


def test_slice_spec_is_address_not_text():
    """表达式文本渲染随第二门语言一起删除；剩下的只有结构化地址。"""
    spec = {"module": "transformer.h.3.attn", "slice": {"dim": [64, 128]}}
    assert IV._specific_slice(spec) == (64, 128)
    TC.validate_address({"atom": "act", "module": spec["module"], "slice": spec["slice"]})


def test_slice_runtime_out_of_range_is_metric_error():
    t = torch.zeros(2, 8)                     # 末轴宽 8
    with pytest.raises(TC.MetricError):
        IV._apply_tensor(t.clone(), _spec(6, 10), None)


@pytest.mark.parametrize("bad", [
    {"dim": [0, 4], "extra": 1},
    {"dim": [0]},
    {"dim": [3, 3]},
    {"dim": [-1, 4]},
    {"dim": [2.0, 4]},
    {"dim": [True, 4]},
    {"slice": "0:4"},
])
def test_slice_validation_errors(bad):
    with pytest.raises(ValueError):
        TC.validate_slice(bad)


# ------------------------------------------------------------------ T2 干预原语
def test_ablate_equals_zeroing_exact_dims():
    model = _Toy().eval()
    x = torch.arange(2 * 6 * 8, dtype=torch.float32).reshape(2, 6, 8)
    lo, hi = 2, 5
    out, captured, cost = IV.run_intervention(
        model, x, {"h": model.h}, spec=_spec(lo, hi), capture=["h"])
    assert cost == 1
    seen = captured["h"].numpy()
    assert np.all(seen[..., lo:hi] == 0.0)
    keep = np.concatenate([seen[..., :lo], seen[..., hi:]], axis=-1)
    want = np.concatenate([x.numpy()[..., :lo], x.numpy()[..., hi:]], axis=-1)
    np.testing.assert_array_equal(keep, want)
    # loss 也正好等于消融后的和
    assert float(out.loss) == pytest.approx(
        float(np.concatenate([x.numpy()[..., :lo], x.numpy()[..., hi:]], axis=-1).sum()))


def test_scale_zero_equals_ablate_and_one_is_identity():
    model = _Toy().eval()
    x = torch.randn(2, 6, 8)
    spec0 = _spec(1, 4, "scale", scale=0.0)
    spec1 = _spec(1, 4, "scale", scale=1.0)
    out0, cap0, _ = IV.run_intervention(model, x, {"h": model.h}, spec=spec0,
                                        capture=["h"])
    out1, cap1, _ = IV.run_intervention(model, x, {"h": model.h}, spec=spec1,
                                        capture=["h"])
    assert np.all(cap0["h"].numpy()[..., 1:4] == 0.0)
    np.testing.assert_array_equal(cap1["h"].numpy(), x.numpy())
    assert float(out1.loss) == pytest.approx(float(x.sum()))


def test_project_out_removes_mean_direction():
    model = _Toy().eval()
    x = torch.arange(2 * 6 * 8, dtype=torch.float32).reshape(2, 6, 8)
    ids = x
    spec = _spec(2, 6, "project_out")
    v = IV.calibration_direction(model, {"h": model.h}, ids, spec)
    out, cap, _ = IV.run_intervention(model, ids, {"h": model.h}, spec=spec,
                                      direction=v, capture=["h"])
    xs = cap["h"].numpy()[..., 2:6].reshape(-1, 4)
    vv = v.numpy().astype(np.float64)
    proj = xs @ vv
    assert np.max(np.abs(proj)) < 1e-2      # float32 残差
    # 切片以外的维度一个都没动
    np.testing.assert_array_equal(cap["h"].numpy()[..., :2], x.numpy()[..., :2])
    np.testing.assert_array_equal(cap["h"].numpy()[..., 6:], x.numpy()[..., 6:])


def test_input_pre_hook_ablates_exact_input_dims():
    """where="input" 改的是模块输入（c_proj 输入的 [64h,64h+64) 即 head h）。"""
    model = _Toy().eval()
    x = torch.arange(2 * 6 * 8, dtype=torch.float32).reshape(2, 6, 8)
    lo, hi = 2, 5
    out, cap, _ = IV.run_intervention(
        model, x, {"h": model.h}, spec=_spec(lo, hi, where="input"),
        capture=["h"])
    seen = cap["h"].numpy()
    assert np.all(seen[..., lo:hi] == 0.0)
    keep = np.concatenate([seen[..., :lo], seen[..., hi:]], axis=-1)
    want = np.concatenate([x.numpy()[..., :lo], x.numpy()[..., hi:]], axis=-1)
    np.testing.assert_array_equal(keep, want)
    # 上游输入张量本身没被就地改写（pre-hook 先 clone）
    np.testing.assert_array_equal(x.numpy(), torch.arange(
        2 * 6 * 8, dtype=torch.float32).reshape(2, 6, 8).numpy())
    # 默认 where="output" 的行为不变
    _, cap_out, _ = IV.run_intervention(
        model, x, {"h": model.h}, spec=_spec(lo, hi), capture=["h"])
    assert np.all(cap_out["h"].numpy()[..., lo:hi] == 0.0)


def test_bad_where_rejected():
    model = _Toy().eval()
    x = torch.ones(1, 3, 8)
    with pytest.raises(ValueError):
        IV.run_intervention(model, x, {"h": model.h},
                            spec=_spec(0, 4, where="middle"))


def test_mean_ablate_replaces_slice_with_calibration_mean():
    model = _Toy().eval()
    x = torch.arange(2 * 6 * 8, dtype=torch.float32).reshape(2, 6, 8)
    spec = _spec(2, 6, "mean_ablate", where="input")
    v = IV.calibration_direction(model, {"h": model.h}, x, spec)
    _, cap, _ = IV.run_intervention(model, x, {"h": model.h}, spec=spec,
                                    direction=v, capture=["h"])
    seen = cap["h"].numpy()
    want = np.broadcast_to(v.numpy(), seen[..., 2:6].shape)
    np.testing.assert_allclose(seen[..., 2:6], want, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(seen[..., :2], x.numpy()[..., :2])
    np.testing.assert_array_equal(seen[..., 6:], x.numpy()[..., 6:])
    # 不是零：保留量级
    assert np.abs(seen[..., 2:6]).max() > 0.0


def test_shuffle_permutes_positions_with_fixed_seed():
    model = _Toy().eval()
    x = torch.arange(16 * 8, dtype=torch.float32).reshape(1, 16, 8)
    spec = _spec(2, 5, "shuffle", where="input", seed=20261021)
    _, cap1, _ = IV.run_intervention(model, x, {"h": model.h}, spec=spec,
                                     capture=["h"])
    _, cap2, _ = IV.run_intervention(model, x, {"h": model.h}, spec=spec,
                                     capture=["h"])
    s1 = cap1["h"].numpy()[..., 2:5]
    np.testing.assert_array_equal(s1, cap2["h"].numpy()[..., 2:5])
    orig = x.numpy()[..., 2:5]
    np.testing.assert_array_equal(np.sort(s1, axis=1), np.sort(orig, axis=1))
    assert not np.array_equal(s1, orig)          # 位置确实被置换
    np.testing.assert_array_equal(cap1["h"].numpy()[..., :2], x.numpy()[..., :2])
    np.testing.assert_array_equal(cap1["h"].numpy()[..., 5:], x.numpy()[..., 5:])


def test_hooks_removed_in_finally_and_weights_unchanged():
    model = _Toy().eval()
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    x = torch.ones(1, 3, 8)
    IV.run_intervention(model, x, {"h": model.h}, spec=_spec(0, 4), capture=["h"])
    assert sum(len(m._forward_hooks) for m in model.modules()) == 0
    for k, p in model.named_parameters():
        assert torch.equal(before[k], p)


# ------------------------------------------------------------------ T3 候选不变
# 候选生成器随第二门 Python 表达式语言一起退役：`selfdirect.generate_candidates`
# 按 `attention-like / mlp-like` 角色名单造表达式，`commands.probe_impact.build_candidates`
# 按 `.attn.c_proj` 这类模块名造干预候选 —— 正是设计 §2.5 / PY-5 要取消的「靠名字识别对象」，
# 也是 PY-4 要删掉的表达式语言。原两条测试移到
# work/ir_python_standard_20261101/retired/tests/test_intervention_dsl_candidates.py 保留证据。
# 接替路线：IR 模型描述（external/producers/fx_graph_export.py）+ `structure` 组件的结构模式标注；
# 「改名不影响识别」由 integration/tests/test_graph_export_producer.py 钉住。
