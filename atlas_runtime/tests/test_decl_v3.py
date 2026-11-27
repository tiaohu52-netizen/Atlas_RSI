#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_decl_v3.py -- 声明 v3 装配：词表数据化 + 未知角色不静默归类

本文件钉住四组要求（2026-11-02 词表函数化重构后新增覆盖，不修改任何已有测试）：

  V1 **词表不是模块级算子表**（PY-4）：``KIND_BY_ROLE`` 等五张表不得以模块级名字
     存在——模块级「名字→元数据」dict 会被源码闸读成第二张算子表；它们必须由
     ``_vocabulary()`` 在函数内构造（先例：``measure.py`` 契约表、``worker_inputs.arm_keys()``）。
  V2 **通路按角色不按名字**：manifest 角色表里的每个模块都成一条 pathway，kind 由
     角色查表得出；**未知角色的 kind 是 ``projection`` 兜底且不被静默归类**——
     声明可以带未知角色进门，但不得伪造它是什么。
  V3 **量只给存在角色**：某角色不在 manifest 里 ⇒ 不产生它的 observables；
     ``lm_head`` 的输出头通路是单个 ``lm_head``（不是逐层）。
  V4 **summarize 的计数不用数值默认**（PY-6）：``.get(role, 0)`` 形态的缺失折叠
     不得回来；计数字典由 ``Counter`` 产出。

期望值按 SELFMEASURE §2 的语义**独立写出**（不回读实现输出）。
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
if RUNTIME not in sys.path:
    sys.path.insert(0, RUNTIME)

from atlas_runtime import decl_v3  # noqa: E402
from atlas_runtime.contract.generated import artifact_id

#: 固定夹具：两个 attention 模块、一个 mlp、一个输出头、一个 norm、一个未知角色。
MANIFEST = {
    "name": "fixture-model",
    "roles": {
        "attention-like": ["blocks.0.attn", "blocks.1.attn"],
        "mlp-like": ["blocks.0.mlp"],
        "lm_head": ["lm_head"],
        "norm-like": ["model.norm"],
        "mystery-like": ["blocks.0.mystery"],
    },
}


def test_vocabulary_is_not_module_level():
    """V1：五张表不得以模块级名字存在（PY-4 反模式锁定）。"""
    for name in ("KIND_BY_ROLE", "QUANTITIES_BY_ROLE", "UNIT_BY_COMPUTES",
                 "QUANTITY_NAME_BY_COMPUTES", "LAYER_SELECTOR_BY_ROLE"):
        assert not hasattr(decl_v3, name), "%s 又回到模块级了" % name
    vocab = decl_v3._vocabulary()
    assert vocab.kind_by_role["attention-like"] == "attention_mix"
    assert vocab.quantity_name_by_computes["effective_rank"] == \
        "repr.coordinate_energy_effective_count"


def test_pathways_follow_roles_not_names():
    """V2：每个角色模块一条 pathway；未知角色兜底 projection 不静默归类。"""
    decl = decl_v3.to_v3(MANIFEST, model_spec="hf:/fixture")
    by_id = {p["id"]: p for p in decl["pathways"]}
    assert set(by_id) == {"blocks.0.attn", "blocks.1.attn", "blocks.0.mlp",
                          "lm_head", "model.norm", "blocks.0.mystery"}
    assert by_id["blocks.0.attn"]["role"] == "attention-like"
    assert by_id["blocks.0.attn"]["kind"] == "attention_mix"
    assert by_id["lm_head"]["kind"] == "output_projection"
    # 未知角色：进门，但 kind 是兜底值，不伪装成已知机制
    assert by_id["blocks.0.mystery"]["role"] == "mystery-like"
    assert by_id["blocks.0.mystery"]["kind"] == "projection"
    assert decl["schema"] == artifact_id("declaration", 3)
    assert decl["model"] == "hf:/fixture"


def test_observables_only_for_present_roles():
    """V3：缺席角色不产 observables；输出头是单通路不是逐层。"""
    decl = decl_v3.to_v3(MANIFEST)
    obs = decl["observables"]
    # attention-like(2) + mlp-like(2) + norm-like(1) + lm_head(3) = 8；未知角色 0
    assert len(obs) == 8
    assert all(o["path"] != "mystery-like:L" for o in obs)
    head = [o for o in obs if o["path"] == "lm_head"]
    assert sorted(o["computes"] for o in head) == ["logit_entropy", "nll", "top1_hit"]
    assert all(o["unit"] == "nat" for o in head if o["computes"].endswith("entropy"))
    attn = [o for o in obs if o["path"] == "attention-like:L"]
    assert sorted(o["computes"] for o in attn) == ["effective_rank", "rms_norm"]
    # 单位来自产出侧：exp(H) 是 count，rms 折叠带的是激活自己的 scalar
    # （声明层原来手写 `norm`，而已提交产物里 `norm` 从未出现过）
    assert {o["unit"] for o in attn} == {"count", "scalar"}


def test_absent_role_yields_no_observables():
    """V3 补：只给输出头的 manifest 不产出逐层量。"""
    decl = decl_v3.to_v3({"name": "head-only", "roles": {"lm_head": ["lm_head"]}})
    assert [o["path"] for o in decl["observables"]] == ["lm_head"] * 3
    assert decl_v3.to_v3({"name": "none", "roles": {}})["observables"] == []


def test_summarize_counts_without_numeric_default():
    """V4：计数字典齐备且顺序稳定；无数值默认折叠。"""
    decl = decl_v3.to_v3(MANIFEST)
    summary = decl_v3.summarize(decl)
    assert summary["n_pathways"] == 6
    assert summary["pathways_by_role"] == {
        "attention-like": 2, "mlp-like": 1, "lm_head": 1,
        "norm-like": 1, "mystery-like": 1,
    }
    assert summary["n_observables"] == 8
    assert "repr.coordinate_energy_effective_count" in summary["quantities"]
    assert summary["schema"] == artifact_id("declaration", 3)
    # 空声明不得炸
    assert decl_v3.summarize({})["n_pathways"] == 0


def test_declaration_units_come_from_the_producing_formulas():
    """声明里的 observable.unit 只有一个来源：产出这条量的公式声明的单位。

    以前 `decl_v3` 自己写了一张单位表（`rms_norm→norm` 等），而产出侧根本没有 `norm` ——
    已提交产物里 `norm` 一次都没出现过，折叠实际带的是 `scalar`。两套单位互不比对，
    跨实现比较只能停在 `undetermined`。这条测试把来源钉成一个：表或公式改了都跑不掉。
    """
    from atlas_runtime import ir_eval
    from atlas_runtime.decl_v3 import _unit_of
    from atlas_runtime.measure import REGISTRY

    signatures = ir_eval.formula_signatures()
    for computes in REGISTRY.names():
        meta = REGISTRY.describe(computes)
        assert _unit_of(computes) == meta["returns"]
        declared = signatures[meta["formula"]]["ret"]
        if declared.isalpha() and declared not in ("u", "v"):
            # 具名产出单位必须逐字相等；`u` 这类单位变量由实参绑定，不由这里判定。
            assert meta["returns"] == declared, (computes, meta["returns"], declared)
