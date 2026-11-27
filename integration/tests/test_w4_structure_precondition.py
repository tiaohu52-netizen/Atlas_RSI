"""W4 前置验收矩阵：结构路线什么时候才允许替换 ``infer_role`` 的名字兜底。

背景（都是只读事实，不是推断）：

* ``atlas component explain structure`` 的 ``non_authorities`` 明写
  ``name-based object recognition`` / ``assigning a role to an unmatched subgraph``；
* ``external/producers/fx_graph_export.py`` 的已知边界：融合核
  （``scaled_dot_product_attention``）不展开，结构匹配给 ``missing`` 而不猜角色；
  值依赖的 Python 控制流 fx 追不动，整个模块记 ``missing``；
* ``integration/tests/test_structure_pattern_e2e.py`` 已证明按数据流能认出
  attention_like、未命中项保持 ``unannotated`` 且可寻址（真实 CPU fx 图）。

所以「结构路线真能顶替」尚未成立。此时删掉 Python 侧的名字兜底会让融合核 /
控制流 / 尚无结构模式的模型在探针看来不存在 ⇒ 违反判据一与禁止项 1；
加「结构失败就回退名字」又违反禁止项 5。

2026-11-04 补充实测：``atlas_runtime.synth.moe_toy`` 的 ``forward`` 含
``if mask.any():``（值依赖控制流），fx 导出得到 ``nodes == []``、两条
``compute_graph`` 延迟态；空图送进 ``structure.pattern.match`` 返回
``annotations == []``——组件按 ``non_authorities`` 不编角色，这是**正确边界**，
不是覆盖。为此 Rust 侧 ``MissingStructure`` 契约已补
``needs / unlocks / retained`` 三个可选字段（ATLAS.md §1.4 的延迟态三要素），
前端在追踪失败时填充；可复算证据见
``integration/tests/test_graph_export_deferred_state.py``。

本测试**不把 missing / unannotated 当结果**，只登记覆盖事实与删除前置。
当结构模式覆盖面扩大、或控制流阻塞被消除时，本矩阵应当失败并提醒：
先重新做顶替验收（每个运行时角色至少一条 ``structure.pattern.match`` 端到端
证据、融合核与控制流路径的 ``missing`` 已消除、且逐位对账通过），再更新矩阵，
然后才允许删除名字分支。这是为了不让「消 PY-5 数字」跑在能力验证前面。

2026-11-04 补充实测（**声明 ≠ 可用**）：``patterns/norm_like.json`` 声明了
``needs_shape: true``，而旧的 ``fx_graph_export`` 不做形状传播、所有节点
``shape: []`` —— 也就是说归一化类角色在**真实前向图**上从来命中不了，矩阵却
一直把它算作「已覆盖」。导出器现在在样例输入上跑一次 ``ShapeProp``（顶层用
``sample_args``、子模块用上游已导出的 ``tensor_meta`` 造样例），失败记
``shape_propagation`` 延迟态并保留空形状（不猜）；实测 LayerNorm 图能命中
``norm_like``，证据见 ``integration/tests/test_structure_shape_facts.py``。
所以「模式已声明」与「真实图上能命中」必须分开记：3 类声明现在都可用，
但仍有 6 类运行时角色（lm_head / embed-like / ssm-like / moe-block /
moe-router / moe-expert）没有对应模式。

证据分级：这里的模式与角色集合是源码/数据事实（【实测】）；
「顶替是否成立」是判断，需真实模型证据，不在此声称（synthetic-only 不升级）。
"""
from __future__ import annotations

import glob
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 结构模式（下划线风格）到运行时角色（连字符风格）的显式映射。
# 出现未登记的模式角色时，下面的断言会要求先补映射与验收，而不是静默忽略。
_PATTERN_TO_RUNTIME = {
    "attention_like": "attention-like",
    "feed_forward_like": "mlp-like",
    "norm_like": "norm-like",
}

# 当前仍无结构模式覆盖的运行时角色：删名字兜底会直接伤到这些对象。
_UNCOVERED_NOW = {
    "lm_head", "embed-like", "ssm-like", "moe-block", "moe-router", "moe-expert",
}


def _pattern_roles() -> set:
    roles = set()
    for path in sorted(glob.glob(os.path.join(ROOT, "patterns", "*.json"))):
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle)
        for pattern in doc.get("patterns") or []:
            role = pattern.get("role")
            if isinstance(role, str) and role:
                roles.add(role)
    return roles


def _runtime_roles() -> set:
    from atlas_runtime.declaration import ROLE_ORDER
    return {str(role) for role in ROLE_ORDER}


def test_structure_pattern_coverage_is_recorded_not_assumed():
    declared = _pattern_roles()
    assert declared, "patterns/ 下没有声明任何结构模式：结构路线根本未启用"
    unknown = declared - set(_PATTERN_TO_RUNTIME)
    assert not unknown, (
        "出现未登记的结构模式角色 %s：先补映射并做顶替验收，再谈删除名字兜底" % sorted(unknown))

    covered = {_PATTERN_TO_RUNTIME[role] for role in declared}
    runtime = _runtime_roles()
    uncovered = runtime - covered
    assert covered == {"attention-like", "mlp-like", "norm-like"}, (
        "结构模式覆盖面变了（现在是 %s）：必须重新逐角色验收 W4 前置，"
        "再决定是否删除 infer_role 的名字兜底" % sorted(covered))
    assert uncovered == _UNCOVERED_NOW, (
        "未覆盖角色的集合变了（现在是 %s）：更新本验收矩阵，"
        "并给每个新覆盖的角色补一条真实 fx 图 → structure.pattern.match 证据"
        % sorted(uncovered))
    assert len(covered) < len(runtime), (
        "若结构模式已覆盖全部运行时角色，也不能自动删名字兜底："
        "还需证明融合核/控制流路径不再给 missing，并有逐位对账（见模块 docstring）")


def test_control_flow_block_is_still_open():
    """值依赖控制流仍使 MoE 图为空：这是 W4 前置的一条硬阻塞，不是覆盖。

    一旦这里能导出节点，说明前端追踪能力有实质进展：先补 MoE 结构模式与真实图
    证据、逐角色对账，再更新本矩阵，最后才谈删名字兜底。
    """
    torch = pytest.importorskip("torch")
    from atlas_runtime.synth import moe_toy
    from external.producers.fx_graph_export import export_graph

    graph = export_graph(moe_toy(), sample_args=(torch.zeros(1, 4, dtype=torch.long),))
    assert graph["nodes"] == [], (
        "值依赖控制流现在能导出数据流节点了：请补 MoE 结构模式的真实图证据、"
        "重新做 W4 顶替验收并更新本矩阵，再决定是否删除名字兜底")
    assert any("control flow" in str(item.get("found", "")).lower()
               for item in graph.get("missing") or []), (
        "追踪失败的原因必须留在延迟态里，不能悄悄消失")


def test_name_fallback_is_still_present_until_precondition_holds():
    """前置未成立前，名字兜底必须仍在：它是当前能力边界的一部分，不是待删的装饰。"""
    path = os.path.join(ROOT, "atlas_runtime", "declaration.py")
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    assert "def infer_role(" in source
    from atlas_runtime import data_tables
    names = data_tables.entries("declaration_roles", "router_tail_names")
    assert "router" in names and "gate" in names, (
        "infer_role 的路由名兜底被提前删除：先按本模块 docstring 完成顶替验收，"
        "否则融合核/未声明路由的模型会在探针看来不存在（判据一 / 禁止项 1）")
