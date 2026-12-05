"""目标检索：声明形式优先，声明概念关系补齐近义问法，同名 goal 收口到唯一 owner。

选择链: 精确/祈使 > 包含 > 收窄 > 共享词元 > 声明概念关系。放宽级只加候选，
精确级仍先决定；拒绝问法不选方法。

跨 op 同名是约束违规：claimants 编译同一程序时收口到唯一 owner 地址
（goal_resolution.method_identity），否则显式 needs_method_selection
（goal_collisions + conflict.distinguishing）。

问法带关系表未覆盖的实词时，逐对相似度是 underdetermined（分数为空），
并作为 similarity_undetermined 报出，不给 0 分。"""
import hashlib
import json
from pathlib import Path

from atlas_runtime.contract.generated import schema_id
from atlas_runtime.goal_schedule import compile_goal, goal_ownership, similarity
from atlas_runtime.research_context import checkpoint_fingerprint, frame_fingerprint


def operation(name, result, ports=None, **extras):
    return dict(kind="worker", operation=name, schema=result, version=None, automatic=True,
                fixed={}, required=[], constraints=[],
                ports={k: {"schema": v, "required": True} for k, v in (ports or {}).items()},
                **extras)


def methods(goals=None):
    return {
        "worker:gather": operation("gather", "lab.readings", context={"model": "/model", "frame": "/frame"},
                                   subject="/subject", source_calls=1),
        "worker:compare": operation("compare", "lab.distance", {"values": "lab.readings"}),
        "worker:reduce": operation("reduce", "lab.answer", {"distances": "lab.distance"},
                                   goals=goals or ["测量未注册名称的差值"]),
    }


def context(root):
    checkpoint = root / "checkpoint"
    checkpoint.mkdir(exist_ok=True)
    (checkpoint / "params").write_bytes(b"123")
    return {"model": str(checkpoint), "device": "cpu", "frame": {"input_ids": [3]}}


def plan(root, ops, goal="测量未注册名称的差值", **settings):
    request = {"id": "t", "goal": goal, "budget": 20, "derive": settings}
    return compile_goal(request, ops, root, root)


def test_an_exact_goal_outranks_a_relaxed_candidate(tmp_path):
    ops = methods()
    ops["worker:other"] = operation("other", "incompatible", goals=["未注册名称的差值"])
    result = plan(tmp_path, ops, current=context(tmp_path))
    resolution = result["plan"]["goal_resolution"]
    assert resolution["goal_match"]["kind"] == "exact", resolution
    assert resolution["advertised_by"] == ["worker:reduce"], resolution
    assert result["plan"]["status"] == "ready", result["plan"]


def test_a_reworded_question_still_selects_the_declared_goal(tmp_path):
    ops = methods()
    result = plan(tmp_path, ops, goal="帮我测量未注册名称的差值并解释一下", current=context(tmp_path))
    resolution = result["plan"]["goal_resolution"]
    assert resolution["goal_match"]["kind"] == "relaxed", resolution
    assert resolution["advertised_by"] == ["worker:reduce"], resolution
    assert result["plan"]["status"] == "ready", result["plan"]


def test_a_refused_question_selects_nothing(tmp_path):
    ops = methods(goals=["测量未注册名称的差值", "Measure distances in the unfamiliar fixture"])
    result = plan(tmp_path, ops, goal="don't measure distances in the unfamiliar fixture")
    assert result["plan"]["status"] == "unknown_goal", result["plan"]
    assert result["plan"]["goal_resolution"]["advertised_by"] == []


def test_a_goal_claimed_by_two_operations_is_reported(tmp_path):
    ops = methods()
    ops["worker:other"] = operation("other", "incompatible", goals=["测量未注册名称的差值"])
    result = plan(tmp_path, ops, current=context(tmp_path))
    resolution = result["plan"]["goal_resolution"]
    assert result["plan"]["status"] == "needs_method_selection", result["plan"]
    assert resolution["goal_collisions"] == [
        {"goal": "测量未注册名称的差值", "operations": ["worker:other", "worker:reduce"]}
    ], resolution


def test_an_ambiguous_relaxed_match_is_not_a_method_selection(tmp_path):
    ops = {
        "worker:observe": operation("observe", "lab.observation", goals=["注意力算子取证"]),
        "worker:edit": operation("edit", "lab.patch", goals=["注意力算子编辑"]),
    }
    result = plan(tmp_path, ops, goal="注意力算子")
    assert result["plan"]["status"] == "unknown_goal", result["plan"]
    assert result["plan"]["goal_resolution"]["near_misses"], result["plan"]


def test_an_exact_goal_still_plans_the_declared_chain(tmp_path):
    ops = methods()
    result = plan(tmp_path, ops, current=context(tmp_path))
    assert result["plan"]["status"] == "ready", result["plan"]
    steps = result["program"]["steps"]
    assert [step["request"]["op"] for step in steps] == ["gather", "compare", "reduce", "derive_results"]


def test_paraphrases_resolve_to_the_declared_operation_through_declared_concepts(tmp_path):
    ops = methods()
    paraphrases = [
        "compute the difference between unregistered names",
        "measure the gap of names not in the registry",
        "measure the distance between unknown names",
        "measure the difference of unregistered names",
    ]
    expected = {
        paraphrases[0]: ["difference", "measure", "name", "unregistered"],
        paraphrases[1]: ["difference", "measure", "name"],
        paraphrases[2]: ["difference", "measure", "name", "unregistered"],
        paraphrases[3]: ["difference", "measure", "name", "unregistered"],
    }
    for question in paraphrases:
        result = plan(tmp_path, ops, goal=question, current=context(tmp_path))
        resolution = result["plan"]["goal_resolution"]
        assert result["plan"]["status"] == "ready", (question, result["plan"]["status"], resolution)
        assert resolution["advertised_by"] == ["worker:reduce"], (question, resolution)
        assert resolution["goal_match"]["basis"] == "relation", (question, resolution)
        # 契约 id 只有一个来源：Rust 注册表 -> 生成表。报出的 id 必须就是生成表里的那个。
        assert resolution["goal_match"]["relation"] == schema_id("goal_relations"), (question, resolution)
        assert resolution["goal_match"]["score"] > 0, (question, resolution)
        assert resolution["goal_match"]["evidence"]["concepts"] == expected[question]
        assert len(resolution["goal_match"]["evidence"]["surfaces"]) == len(expected[question])


def test_a_question_outside_the_relation_vocabulary_is_undetermined_not_zero(tmp_path):
    record = similarity("how tall is mount everest", "测量未注册名称的差值")
    assert record["kind"] == "undetermined" and record["score"] is None, record
    assert record["evidence"]["question_units"]["latin"] == ["everest", "mount", "tall"]
    result = plan(tmp_path, methods(), goal="how tall is mount everest")
    resolution = result["plan"]["goal_resolution"]
    assert result["plan"]["status"] == "unknown_goal", result["plan"]
    assert resolution["advertised_by"] == [], resolution
    assert resolution["similarity_undetermined"][0]["operation"] == "worker:reduce", resolution
    assert resolution["available_goals"] == ["测量未注册名称的差值"], resolution


def test_an_imperative_refusal_is_distinct_from_a_noun_phrase_negation(tmp_path):
    ops = methods()
    refused = plan(tmp_path, ops, goal="don't measure distances in the unfamiliar fixture")
    assert refused["plan"]["status"] == "unknown_goal", refused["plan"]
    assert refused["plan"]["goal_resolution"]["advertised_by"] == []
    matched = plan(tmp_path, ops, goal="measure the gap of names not in the registry",
                   current=context(tmp_path))
    assert matched["plan"]["status"] == "ready", matched["plan"]
    assert matched["plan"]["goal_resolution"]["goal_match"]["basis"] == "relation"


def test_identical_declarations_resolve_to_one_owner_operation(tmp_path):
    ops = methods()
    ops["worker:reduce_twin"] = operation("reduce", "lab.answer", {"distances": "lab.distance"},
                                          goals=["测量未注册名称的差值"])
    result = plan(tmp_path, ops, current=context(tmp_path))
    resolution = result["plan"]["goal_resolution"]
    assert result["plan"]["status"] == "ready", result["plan"]
    assert resolution["method_identity"] == {
        "goals": ["测量未注册名称的差值"],
        "operations": ["worker:reduce", "worker:reduce_twin"],
        "selected": "worker:reduce",
        "basis": "identical planning declarations"}, resolution
    assert resolution["advertised_by"] == ["worker:reduce"], resolution
    assert resolution["goal_collisions"] == [
        {"goal": "测量未注册名称的差值", "operations": ["worker:reduce", "worker:reduce_twin"]}]


def test_distinct_declarations_sharing_a_goal_stay_an_explicit_choice(tmp_path):
    ops = methods()
    ops["worker:other"] = operation("other", "incompatible",
                                    goals=["测量未注册名称的差值", "量化读取的最稳健配方"])
    result = plan(tmp_path, ops, current=context(tmp_path))
    resolution = result["plan"]["goal_resolution"]
    assert result["plan"]["status"] == "needs_method_selection", result["plan"]
    assert resolution["conflict"]["operations"] == ["worker:other", "worker:reduce"], resolution
    assert resolution["conflict"]["distinguishing"]["worker:other"] == ["量化读取的最稳健配方"]
    assert "method_identity" not in resolution, resolution


def test_the_one_owner_rule_reports_every_duplicate_phrase():
    unique = methods()
    assert goal_ownership(unique) == []
    duplicated = methods()
    duplicated["worker:other"] = operation("other", "incompatible", goals=["测量未注册名称的差值"])
    assert goal_ownership(duplicated) == [
        {"goal": "测量未注册名称的差值", "operations": ["worker:other", "worker:reduce"]}]