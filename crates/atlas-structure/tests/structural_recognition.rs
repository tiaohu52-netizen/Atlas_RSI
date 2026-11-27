//! 识别只读结构，不读名字（设计 §2.5 / ATLAS.md 判据 1）。

mod common;

use atlas_structure::{compute, pattern::PatternSet, r#match::MatchKind, NodeKind, SCHEMA_PATTERN_SET};
use common::{annotation_of, graph, kind, node, request, role_objects};
use serde_json::json;

/// 一张纯按数据流写的图：id 是 `n0..`，属性里只有通用数据流事实。
/// 夹具里没有任何架构词汇，所以「命中」只能来自缩并→沿轴归一→缩并这个形状本身。
fn mixed_graph() -> serde_json::Value {
    json!([
        node("n0", "constant", &[]),
        node("n1", "parameter", &[]),
        node("n2", "parameter", &[]),
        node("n3", "parameter", &[]),
        node("n10", "parameter", &[]),
        node("n4", "contract", &["n0", "n1"]),
        node("n5", "contract", &["n0", "n2"]),
        node("n6", "contract", &["n0", "n3"]),
        node("n7", "contract", &["n4", "n5"]),
        node("n8", "softmax", &["n7"]),
        node("n9", "contract", &["n8", "n6"]),
        node("n11", "contract", &["n9", "n10"]),
    ])
}

#[test]
fn attention_like_matches_a_graph_named_only_by_position() {
    let input = request(&mixed_graph(), &["attention_like"]);
    let document = compute(&input).expect("匹配不应失败");
    let hits = role_objects(&document, "attention_like");
    assert_eq!(hits, vec!["n9".to_string()], "命中对象应当是那条加权缩并的输出");
    let annotation = annotation_of(&document, "n9");
    assert_eq!(annotation.pattern_id.as_deref(), Some("attention_like"));
    assert_eq!(annotation.confidence, MatchKind::Exact);
    assert!(annotation.missing.is_empty(), "精确命中不该带缺失说明");
    assert_eq!(
        annotation.members,
        vec!["n4", "n5", "n6", "n7", "n8", "n9"]
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>(),
    );
}

#[test]
fn the_two_way_variant_matches_too_because_the_third_path_is_optional() {
    // 两路版本：没有独立第三路，加权缩并的第二个输入就是其中一路。
    let nodes = json!([
        node("n0", "constant", &[]),
        node("n1", "parameter", &[]),
        node("n2", "parameter", &[]),
        node("n3", "contract", &["n0", "n1"]),
        node("n4", "contract", &["n0", "n2"]),
        node("n5", "contract", &["n3", "n4"]),
        node("n6", "softmax", &["n5"]),
        node("n7", "contract", &["n6", "n4"]),
    ]);
    let document = compute(&request(&nodes, &["attention_like"])).expect("两路版本也该能算");
    assert_eq!(role_objects(&document, "attention_like"), vec!["n7".to_string()]);
}

#[test]
fn renaming_every_source_and_attribute_does_not_change_the_annotation() {
    // 同一张图，两种完全不同的命名（含 attrs 里的原始算子名与模块路径）。
    // 输出必须逐字一致：**任何判定分支都不读这些字段**（§2.5 / PY-5）。
    let plain = compute(&request(&mixed_graph(), &["attention_like"])).unwrap();
    let renamed_nodes = json!([
        { "id": "a0", "kind": "constant", "inputs": [], "attrs": {"target": "root.input_tensor"}, "origin": "blk_9/m0" },
        { "id": "a1", "kind": "parameter", "inputs": [], "attrs": {"param": "w.7.0"}, "origin": "blk_9/w.7.0" },
        { "id": "a2", "kind": "parameter", "inputs": [], "attrs": {"param": "w.7.1"}, "origin": "blk_9/w.7.1" },
        { "id": "a3", "kind": "parameter", "inputs": [], "attrs": {"param": "w.7.2"}, "origin": "blk_9/w.7.2" },
        { "id": "a10", "kind": "parameter", "inputs": [], "attrs": {"param": "w.7.3"}, "origin": "blk_9/w.7.3" },
        { "id": "a4", "kind": "contract", "inputs": ["a0", "a1"], "attrs": {"graph_name": "blk_9.mix_a", "target": "aten.mm.default"}, "origin": "blk_9.mix_a" },
        { "id": "a5", "kind": "contract", "inputs": ["a0", "a2"], "attrs": {"graph_name": "blk_9.mix_b", "target": "aten.mm.default"}, "origin": "blk_9.mix_b" },
        { "id": "a6", "kind": "contract", "inputs": ["a0", "a3"], "attrs": {"graph_name": "blk_9.mix_c", "target": "aten.mm.default"}, "origin": "blk_9.mix_c" },
        { "id": "a7", "kind": "contract", "inputs": ["a4", "a5"], "attrs": {"graph_name": "blk_9.hold"}, "origin": "blk_9.hold" },
        { "id": "a8", "kind": "softmax", "inputs": ["a7"], "attrs": {"graph_name": "blk_9.spread"}, "origin": "blk_9.spread" },
        { "id": "a9", "kind": "contract", "inputs": ["a8", "a6"], "attrs": {"graph_name": "blk_9.gather_weights"}, "origin": "blk_9.gather_weights" },
        { "id": "a11", "kind": "contract", "inputs": ["a9", "a10"], "attrs": {"graph_name": "blk_9.out"}, "origin": "blk_9.out" },
    ]);
    let renamed = compute(&request(&renamed_nodes, &["attention_like"])).unwrap();
    let relative = |document: &atlas_structure::RoleAnnotationDocument| {
        let mut ids: Vec<String> = document
            .annotations
            .iter()
            .filter(|item| item.pattern_id.is_some())
            .map(|item| format!("{}::{:?}:{}", item.role, item.confidence, item.members.len()))
            .collect();
        ids.sort();
        ids
    };
    assert_eq!(
        relative(&plain),
        relative(&renamed),
        "改名之后标注变了 ⇒ 识别仍然依赖名字"
    );
}

#[test]
fn a_pattern_the_crate_has_never_seen_still_adds_a_role() {
    // 模式是数据：调用方可以自带任何新模式，不需要本 crate 认识它，也不需要重编译。
    let input = request(&mixed_graph(), &[]);
    let mut with_custom = input;
    let set: PatternSet = serde_json::from_value(json!({
        "schema": SCHEMA_PATTERN_SET,
        "patterns": [{
            "id": "user_pattern_2026_11_01",
            "role": "weighted_mixer",
            "nodes": [
                { "var": "spread", "kinds": ["softmax"] },
                { "var": "applied", "kinds": ["contract"] }
            ],
            "edges": [{ "from": "spread", "to": "applied" }]
        }]
    }))
    .expect("用户模式必须能按线格式进来");
    with_custom.patterns = set.patterns.clone();
    let document = compute(&with_custom).expect("计算不应失败");
    assert_eq!(
        role_objects(&document, "weighted_mixer"),
        vec!["n9".to_string()],
        "用户自带的模式应产生它自己声明的角色"
    );
}

#[test]
fn an_unseen_primitive_name_stays_addressable_and_matchable_by_data() {
    // 词表开放：前端写一个本 crate 没列出的原语名，既不被拒绝，也能被用户模式命中。
    let nodes = json!([
        { "id": "n0", "kind": "constant", "inputs": [] },
        { "id": "n1", "kind": "unlisted_mix", "inputs": ["n0"], "attrs": {"op": "mix_pairs"} },
    ]);
    let input = request(&nodes, &[]);
    let document = compute(&input).expect("未知原语不该是错误");
    assert_eq!(document.annotations.len(), 2, "两个节点都该各自可寻址");
    assert!(document
        .annotations
        .iter()
        .all(|item| item.role == atlas_structure::ROLE_UNANNOTATED));
    assert_eq!(kind("unlisted_mix"), NodeKind::Unnamed("unlisted_mix".to_string()));

    let set: PatternSet = serde_json::from_value(json!({
        "schema": SCHEMA_PATTERN_SET,
        "patterns": [{
            "id": "unlisted_mix_user",
            "role": "user_listed_like",
            "nodes": [{ "var": "turn", "kinds": ["unlisted_mix"], "attrs": [{ "key": "op", "equals": "mix_pairs" }] }],
            "edges": []
        }]
    }))
    .unwrap();
    let mut with_user = request(&nodes, &[]);
    with_user.patterns = set.patterns;
    let matched = compute(&with_user).unwrap();
    assert_eq!(role_objects(&matched, "user_listed_like"), vec!["n1".to_string()]);
    assert!(graph(&mixed_graph()).validate().is_ok());
}
