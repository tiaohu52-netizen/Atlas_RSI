"""新空间模块族的接线体检与新旧场景**身份对账**。

背景：13 个 ``space_*`` 模块长期只有彼此 import、零外部消费者、零测试覆盖。
本轮修掉两个真实缺陷后才跑得起来：

* ``space_views`` 从 ``space_schema`` 导入 ``role_cn``，而它属于 ``space_data``
  ⇒ 整族模块一 import 就断；
* ``space_declaration._numeric_segment`` 只认纯数字段，运行时声明常见的
  ``layer0.attn`` 写法被丢掉 ⇒ 角色清单型声明在新模块里产出 0 个实例。

这里钉住三件事：模块链可导入、角色清单不再丢实例、以及**所有声明形态下
新旧构建器的实例 id / 边 id / 数量逐一相等**。最后一条是「把 build_scene 切到
新模块、删旧实现」的前置：身份对不上就切，会让模型在场景里消失（判据一）。

边界：本测试只验身份，不宣称产物等价。新模块目前还会多出 ``gaps``（缺失显式登记）、
timeline 的状态字段、以及 IR 几何元数据；这些差异需要消费方验收后才能切换。
证据分级：这里的 decl 都是合成夹具，**synthetic-only**，不构成 real_evidence。
"""
from __future__ import annotations

import importlib

import pytest

MODULES = (
    "space_cards", "space_data", "space_declaration", "space_fields",
    "space_geometry", "space_instances", "space_internals", "space_ir",
    "space_mounts", "space_schema", "space_values", "space_views",
)

DECLS = {
    "empty": {},
    "structure_dense": {
        "name": "dense", "n_params": 1000, "n_layers": 2, "n_modules": 6,
        "structure": {"layers": [
            {"index": 0, "params": 500, "blocks": {
                "attn": {"role": "attention-like", "params": 200, "n_tensors": 2},
                "mlp": {"role": "mlp-like", "params": 300, "n_tensors": 2}}},
            {"index": 1, "params": 500, "blocks": {
                "attn": {"role": "attention-like", "params": 200, "n_tensors": 2},
                "mlp": {"role": "mlp-like", "params": 300, "n_tensors": 2}}},
        ]},
        "capabilities": {"is_moe": False, "n_experts": 0,
                         "layer_kinds": {"attention-like": 2, "mlp-like": 2}},
    },
    "structure_moe": {
        "name": "moe", "n_params": 2000, "n_layers": 2, "n_modules": 8,
        "structure": {"layers": [
            {"index": 0, "params": 1000, "blocks": {
                "attn": {"role": "attention-like", "params": 200, "n_tensors": 2},
                "router": {"role": "moe-router", "params": 100, "n_tensors": 1},
                "experts.0": {"role": "moe-expert", "params": 350, "n_tensors": 2},
                "experts.1": {"role": "moe-expert", "params": 350, "n_tensors": 2}}},
            {"index": 1, "params": 1000, "blocks": {
                "attn": {"role": "attention-like", "params": 200, "n_tensors": 2},
                "router": {"role": "moe-router", "params": 100, "n_tensors": 1},
                "experts.0": {"role": "moe-expert", "params": 350, "n_tensors": 2},
                "experts.1": {"role": "moe-expert", "params": 350, "n_tensors": 2}}},
        ]},
        "capabilities": {"is_moe": True, "n_experts": 2},
    },
    "roles_one_layer": {"n_layers": 1, "roles": {"attention-like": ["layer0.attn"]}},
    "roles_dense": {
        "n_layers": 2, "n_params": 1000, "n_modules": 6,
        "roles": {"attention-like": ["layer0.attn", "layer1.attn"],
                  "mlp-like": ["layer0.mlp", "layer1.mlp"]},
        "capabilities": {"is_moe": False, "n_experts": 0},
    },
}


@pytest.mark.parametrize("name", MODULES)
def test_space_module_imports(name):
    """整族模块必须能独立导入：一个错误 import 曾让 12 个模块全部不可用。"""
    assert importlib.import_module("atlas_runtime." + name) is not None


def test_roles_style_layer_labels_are_not_dropped():
    """``layer0.attn`` 里的 0 是结构坐标；丢掉它等于让模型在场景里消失。"""
    from atlas_runtime import space_declaration

    assert space_declaration._numeric_segment("layer0.attn") == 0
    assert space_declaration._numeric_segment("layers.12.attn") == 12
    layers, gaps = space_declaration.structure_layers(
        DECLS["roles_one_layer"])
    assert len(layers) == 1
    assert list(layers[0]["blocks"]), "角色清单型声明必须铺出至少一个块"
    assert gaps, "逐块参数量未知必须登记缺口，不能静默当 0"


def _new_scene(decl):
    """用新模块族组装的场景（与被测生产路径隔开，仅用于对账）。"""
    from atlas_runtime import (space_declaration, space_fields, space_instances,
                               space_schema, space_views)
    from atlas_runtime.space_ir import SpaceIr

    channel = SpaceIr("ir.space.scene.reconcile")
    attrib, gaps = space_declaration.build_attribution(decl)
    instances, gi = space_instances.build_instances(decl, ir=channel)
    gaps = list(gaps) + list(gi)
    route_edges, gr = space_instances.build_route_edges(decl, instances, ir=channel)
    gaps += list(gr)
    fields, gf = space_fields.build_fields(decl, None, ir=channel, attribution=attrib)
    gaps += list(gf)
    return space_schema.SceneSpec(
        model=space_schema.model_summary(decl),
        instances=instances,
        edges=space_instances.build_residual_edges(instances) + route_edges,
        fields=fields,
        timeline=space_views.build_timeline(decl, fields),
        views=space_views.build_views(decl, instances, fields, ir=channel, gaps=gaps),
        mounts=[], internals=[], gaps=gaps,
    ).to_dict()


@pytest.mark.parametrize("name", sorted(DECLS))
def test_scene_identity_matches_legacy_builder(name):
    """切换前置：新旧场景的实例/边身份与数量必须逐一相等。"""
    from atlas_runtime import space_builder

    decl = DECLS[name]
    old = space_builder.build_scene(decl, None).to_dict()
    new = _new_scene(decl)
    old_ids = [item["id"] for item in old["instances"]]
    new_ids = [item["id"] for item in new["instances"]]
    assert new_ids == old_ids, (name, old_ids, new_ids)
    new_edge_ids = [e["id"] for e in new["edges"]]
    assert len(new_edge_ids) == len(old["edges"]), name
    if name == "structure_moe":
        # 显式记账的已知差异：旧实现会写出 `res.L0.attn->L1.0` 这种指向
        # **不存在实例**的端点；新模块按 `build_route_edges` 的纪律引用真实
        # 实例（`L1.experts.0`）。不要求复现旧缺陷，改验更强的不变式。
        assert all(e["from"] in new_ids and e["to"] in new_ids
                   for e in new["edges"]), "每条边的端点必须是场景里的实例"
        assert any("experts." in eid for eid in new_edge_ids)
    else:
        assert new_edge_ids == [e["id"] for e in old["edges"]], name
    for key in ("views", "fields", "mounts", "internals"):
        assert len(new[key]) == len(old[key]), (name, key)
