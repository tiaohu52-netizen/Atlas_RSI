//! 类型层单元测试：词表开放、位置序、缺失不折叠、契约可反查。
//!
//! 设计要求的三条硬性质放在 `tests/` 里（结构匹配、LayerNorm/RMSNorm 渲染差异、
//! 结构重复、非 Transformer 图）；这里只钉住类型本身的不变量。

use super::*;
use serde_json::json;
use crate::canonical::{canonicalize, compare, CanonicalError, CompareStatus, GraphPairRequest};

#[test]
fn node_kind_keeps_unknown_names_instead_of_folding_them() {
    // 词表开放：未知的原语名必须原样保留（折叠成 other 就是丢信息，报错就是挡在语言外）。
    let parsed: NodeKind = serde_json::from_value(json!("some_frontend_primitive")).unwrap();
    assert_eq!(parsed, NodeKind::Unnamed("some_frontend_primitive".to_string()));
    assert_eq!(serde_json::to_string(&parsed).unwrap(), "\"some_frontend_primitive\"");
    assert!(!parsed.is_known_primitive());
    assert_eq!(
        serde_json::to_string(&NodeKind::Contract).unwrap(),
        "\"contract\""
    );
}

#[test]
fn axis_len_accepts_positional_and_named_shapes() {
    // 生产者的 `_shape_of` 给的是**按位置的纯数字**；命名轴是另一种真实情况。两者都得能进。
    let positional: Vec<AxisLen> = serde_json::from_value(json!([8, 16])).unwrap();
    assert_eq!(positional.len(), 2);
    assert_eq!(positional[0].length(), Some(8));
    assert_eq!(positional[0].axis(), None);
    let named: Vec<AxisLen> = serde_json::from_value(json!([
        {"axis": "seq", "length": 128},
        {"axis": "last_dim"}
    ]))
    .unwrap();
    assert_eq!(named[0].length(), Some(128));
    assert_eq!(named[1].length(), None, "长度导不出就是 None，不补 0");
    assert_eq!(named[1].axis().unwrap(), "last_dim");
}

#[test]
fn graph_keeps_unknown_top_level_fields() {
    // 生产者今天写 `dtype_default`，明天写别的：不许因为 Rust 没预想而丢字段。
    let graph: ModelGraph = serde_json::from_value(json!({
        "schema": SCHEMA_MODEL_GRAPH,
        "model_digest": "sha256:dead",
        "nodes": [{"id": "n0", "kind": "constant", "inputs": []}],
        "dtype_default": "torch.float32"
    }))
    .unwrap();
    assert_eq!(graph.extensions["dtype_default"], json!("torch.float32"));
    assert_eq!(graph.nodes[0].kind, NodeKind::Constant);
}

#[test]
fn graph_rejects_a_cycle_and_dangling_input_but_never_missing_shape() {
    let cyclic: ModelGraph = serde_json::from_value(json!({
        "schema": SCHEMA_MODEL_GRAPH, "model_digest": "d",
        "nodes": [
            {"id": "n0", "kind": "element_wise", "inputs": ["n1"]},
            {"id": "n1", "kind": "element_wise", "inputs": ["n0"]}
        ]
    }))
    .unwrap();
    assert!(matches!(cyclic.validate(), Err(StructureError::Cyclic(_))));

    let dangling: ModelGraph = serde_json::from_value(json!({
        "schema": SCHEMA_MODEL_GRAPH, "model_digest": "d",
        "nodes": [{"id": "n0", "kind": "contract", "inputs": ["ghost"]}]
    }))
    .unwrap();
    assert!(matches!(
        dangling.validate(),
        Err(StructureError::UnknownInput { .. })
    ));

    // 没有形状、没有单位、没有 axes：完全合法的一张图，只是可读面有限。
    let sparse: ModelGraph = serde_json::from_value(json!({
        "schema": SCHEMA_MODEL_GRAPH, "model_digest": "d",
        "nodes": [{"id": "n0", "kind": "contract", "inputs": []}]
    }))
    .unwrap();
    assert!(sparse.validate().is_ok());
}

#[test]
fn shipped_pattern_data_is_parseable_and_named_by_id() {
    let patterns = pattern::shipped_patterns().expect("分发模式必须能解析");
    let ids: Vec<&str> = patterns.iter().map(|pattern| pattern.id.as_str()).collect();
    assert_eq!(ids, pattern::shipped_ids());
    assert_eq!(ids.len(), 3, "随数据分发三个模式");
    for item in &patterns {
        item.validate().unwrap_or_else(|error| panic!("{} 无效：{error}", item.id));
    }
}

#[test]
fn unknown_shipped_pattern_id_is_an_error_not_a_silent_empty() {
    let set: PatternSet = serde_json::from_value(json!({
        "schema": SCHEMA_PATTERN_SET,
        "shipped": ["no_such_pattern"]
    }))
    .unwrap();
    assert!(matches!(
        set.resolve(),
        Err(StructureError::UnknownShippedPattern(_, _))
    ));
}

#[test]
fn every_registered_kind_has_a_schema_and_round_trips_its_id() {
    assert_eq!(schema::SCHEMA_KINDS.len(), schema::SCHEMA_IDS.len());
    for kind in schema::SCHEMA_KINDS {
        assert!(schema::schema_of(kind).is_some(), "kind `{kind}` 没有 schema");
        let (_, id) = schema::SCHEMA_IDS
            .iter()
            .find(|(mapped, _)| *mapped == kind)
            .expect("kind 不在 SCHEMA_IDS");
        assert_eq!(schema::kind_of_schema(id), Some(kind));
    }
    assert_eq!(schema::kind_of_schema("atlas.not_registered/1"), None);
    assert!(schema::schema_of("not_registered").is_none());
}

#[test]
fn canonical_fingerprint_ignores_node_and_origin_names_but_preserves_input_order() {
    let make = |ids: [&str; 3], inputs: [&str; 2]| -> ModelGraph {
        serde_json::from_value(json!({
            "schema": SCHEMA_MODEL_GRAPH, "model_digest": "ignored",
            "nodes": [
                {"id": ids[0], "kind": "constant", "inputs": [], "attrs": {"role": "left"}, "origin": "source-A"},
                {"id": ids[1], "kind": "constant", "inputs": [], "attrs": {"role": "right"}, "origin": "source-B"},
                {"id": ids[2], "kind": "element_wise", "inputs": inputs, "attrs": {"op": "combine"}}
            ]
        })).unwrap()
    };
    let first = make(["a", "b", "c"], ["a", "b"]);
    let renamed = make(["x", "y", "z"], ["x", "y"]);
    let swapped = make(["x", "y", "z"], ["y", "x"]);
    let none = Vec::new();
    assert_eq!(canonicalize(&first, &none, 10_000).unwrap().canonical, canonicalize(&renamed, &none, 10_000).unwrap().canonical);
    assert_ne!(canonicalize(&first, &none, 10_000).unwrap().canonical, canonicalize(&swapped, &none, 10_000).unwrap().canonical);
}

#[test]
fn canonical_extensions_are_stable_and_digest_is_deterministic() {
    let graph: ModelGraph = serde_json::from_value(json!({
        "schema": SCHEMA_MODEL_GRAPH, "model_digest": "d",
        "nodes": [{"id": "n", "kind": "constant", "inputs": []}],
        "vendor_extension": {"z": 2, "a": 1}
    })).unwrap();
    let filters = Vec::new();
    let a = canonicalize(&graph, &filters, 100).unwrap();
    let b = canonicalize(&graph, &filters, 100).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.sha256.len(), 64);
    assert!(a.canonical.contains("vendor_extension"));
}

#[test]
fn canonical_cycle_and_budget_exhaustion_are_unresolved() {
    let cycle: ModelGraph = serde_json::from_value(json!({
        "schema": SCHEMA_MODEL_GRAPH, "model_digest": "d",
        "nodes": [{"id": "a", "kind": "element_wise", "inputs": ["b"]}, {"id": "b", "kind": "element_wise", "inputs": ["a"]}]
    })).unwrap();
    assert_eq!(canonicalize(&cycle, &[], 100), Err(CanonicalError::Cycle));
    let graph: ModelGraph = serde_json::from_value(json!({
        "schema": SCHEMA_MODEL_GRAPH, "model_digest": "d",
        "nodes": [{"id": "a", "kind": "constant", "inputs": []}]
    })).unwrap();
    assert_eq!(canonicalize(&graph, &[], 0), Err(CanonicalError::BudgetExhausted));
    let result = compare(&GraphPairRequest { schema: SCHEMA_CANONICAL_REQUEST.to_string(), left: Some(graph.clone()), right: Some(graph), filtered_fields: vec![], budget: 0 });
    assert_eq!(result.status, CompareStatus::Unresolved);
}

#[test]
fn pattern_predicate_distinguishes_absent_information_from_conflict() {
    // 「属性没写」与「属性写了但值不符」是两件事：前者是 missing，后者是结构不符。
    let predicate = AttrPredicate {
        key: "op".to_string(),
        equals: Some(json!("add")),
        one_of: Vec::new(),
        present: None,
    };
    let empty = graph::GraphNode {
        id: "n0".to_string(),
        kind: NodeKind::ElementWise,
        inputs: Vec::new(),
        attrs: Default::default(),
        shape: Vec::new(),
        unit: None,
        origin: None,
    };
    assert!(matches!(
        predicate.evaluate(&empty.attrs),
        Predicate::Absent(_)
    ));
}
