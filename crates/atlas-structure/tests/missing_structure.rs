//! 匹配不上不是失败，也不是 `other`（设计 §2.5 第三条）。

mod common;

use atlas_structure::{
    compute, r#match::MatchKind, RoleAnnotationDocument, ROLE_UNANNOTATED, SCHEMA_MODEL_GRAPH,
    SCHEMA_ROLE_ANNOTATION,
};
use common::{assert_every_node_is_addressable, missing_text, node, request, role_objects};
use serde_json::json;

/// 与注意力类夹具同形，但**那条沿轴归一的节点不存在**（分数直接进了加权缩并）。
fn almost_graph() -> serde_json::Value {
    json!([
        node("n0", "constant", &[]),
        node("n1", "parameter", &[]),
        node("n2", "parameter", &[]),
        node("n3", "parameter", &[]),
        node("n4", "contract", &["n0", "n1"]),
        node("n5", "contract", &["n0", "n2"]),
        node("n6", "contract", &["n0", "n3"]),
        node("n7", "contract", &["n4", "n5"]),
        node("n8", "reduce", &["n7"]),
        node("n9", "contract", &["n8", "n6"]),
    ])
}

#[test]
fn an_almost_match_names_what_is_absent_and_keeps_the_role_unannotated() {
    let input = request(&almost_graph(), &["attention_like"]);
    let graph = input.graph.clone();
    let document = compute(&input).expect("差一点命中绝不是错误");

    assert!(
        role_objects(&document, "attention_like").is_empty(),
        "缺结构信息时不许把角色默认成模式名"
    );
    let near: Vec<&_> = document
        .annotations
        .iter()
        .filter(|item| item.pattern_id.as_deref() == Some("attention_like"))
        .collect();
    assert_eq!(near.len(), 1, "应当恰好有一条针对该模式的近似说明：{near:?}");
    let item = near[0];
    assert_eq!(item.role, ROLE_UNANNOTATED);
    assert_eq!(item.object_id, "n9");
    let ratio = match &item.confidence {
        MatchKind::Structural { covered_ratio } => *covered_ratio,
        other => panic!("近似命中不该是精确：{other:?}"),
    };
    assert!(ratio > 0.0 && ratio < 1.0, "覆盖比例应当落在 (0,1)：{ratio}");
    assert!(!item.missing.is_empty());
    let text = missing_text(&document);
    assert!(text.contains("softmax"), "要指名缺的是哪条结构：{text}");
    assert!(text.contains("沿轴归一") || text.contains("softmax"), "{text}");
    assert_every_node_is_addressable(&graph, &document);
    assert!(
        !document
            .annotations
            .iter()
            .any(|annotation| annotation.role == "other"),
        "不许把认不出的东西折叠进 other 桶"
    );
}

#[test]
fn a_non_transformer_chain_is_fully_addressable_with_zero_matches_and_no_error() {
    // 一条卷积/池化链，只用通用数据流原语表达；没有任何分发模式命中它。
    let nodes = json!([
        node("n0", "constant", &[]),
        node("n1", "parameter", &[]),
        node("n2", "contract", &["n0", "n1"]),
        node("n3", "reduce", &["n2"]),
        node("n4", "element_wise", &["n3"]),
        node("n5", "reduce", &["n4"]),
        node("n6", "contract", &["n5"]),
    ]);
    let input = request(&nodes, &["attention_like", "feed_forward_like", "norm_like"]);
    let graph = input.graph.clone();
    let document: RoleAnnotationDocument = compute(&input).expect("非 Transformer 的图也必须能算");
    let matched: Vec<&_> = document
        .annotations
        .iter()
        .filter(|annotation| annotation.pattern_id.is_some())
        .collect();
    assert!(
        matched.is_empty(),
        "没有任何模式该命中这张图：{matched:?}"
    );
    assert!(document.annotations.iter().all(|annotation| annotation.role == ROLE_UNANNOTATED));
    assert_every_node_is_addressable(&graph, &document);
    assert_eq!(document.model_digest, "sha256:fixture");
    assert_eq!(document.schema, SCHEMA_ROLE_ANNOTATION);
    // 每个节点各自可寻址：七个节点七条标注（没有模式、也没有重复组把它们并起来）。
    assert_eq!(document.annotations.len(), graph.nodes.len());
    assert!(document.repeats.is_empty());
}

#[test]
fn an_empty_graph_is_not_an_error() {
    // 空图（前端什么也没导出来）：合法文档，零标注；缺失由生产者的 missing 字段说清楚。
    let input: atlas_structure::PatternRequest = serde_json::from_value(json!({
        "graph": {
            "schema": SCHEMA_MODEL_GRAPH,
            "model_digest": "sha256:unknown",
            "nodes": [],
            "missing": [{
                "what": "compute_graph",
                "expected": "可追踪的前向图",
                "found": "Python 侧追踪失败：ValueError: graph is empty"
            }]
        },
        "shipped": ["norm_like"]
    }))
    .unwrap();
    let document = compute(&input).expect("空图不是错误");
    assert!(document.annotations.is_empty());
    assert!(
        document
            .missing
            .iter()
            .any(|entry| entry.what == "compute_graph"),
        "生产者的缺失要原样透传"
    );

    // 与之相对：文档本身不成立（输入指向不存在的节点）才是错误，不静默断边。
    let broken = request(
        &json!([{"id": "n0", "kind": "contract", "inputs": ["ghost"]}]),
        &["norm_like"],
    );
    assert!(matches!(
        compute(&broken),
        Err(atlas_structure::StructureError::UnknownInput { .. })
    ));
}
