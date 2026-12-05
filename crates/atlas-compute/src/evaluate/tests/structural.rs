//! 结构性查询类测试：模型声明、可见性、facet 缺失与可达份额。

use super::*;

#[test]
fn only_a_model_declaration_is_enough_for_structural_queries() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::White,
        json!({"modules": ["a", "b", "c"], "n_params": {"value": 12, "unit": "count"}}),
    );
    let result = evaluate(&structural_computation(vec![model])).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(3)));
    assert_eq!(result.outputs[1].value, Some(json!(12)));
    assert!(result.provenance.needs_backend.is_empty());
}

#[test]
fn black_objects_refuse_structural_queries() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::Black,
        json!({"modules": ["a"]}),
    );
    let result = evaluate(&structural_computation(vec![model])).unwrap();
    assert_eq!(result.status, ComputeStatus::NeedsBackend);
    assert!(result
        .provenance
        .needs_backend
        .iter()
        .any(|item| item.op == "atlas.object.facet"));
    // 依赖待执行节点的下游也必须在待执行集合里，分片才不会漏节点。
    assert!(result
        .provenance
        .needs_backend
        .iter()
        .any(|item| item.node == "n1"));
    assert!(result.outputs.iter().all(|item| item.value.is_none()));
}

#[test]
fn undeclared_visibility_is_missing_not_allowed() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::Unknown,
        json!({"modules": ["a"]}),
    );
    let result = evaluate(&structural_computation(vec![model])).unwrap();
    assert_eq!(result.status, ComputeStatus::Missing);
    assert!(result.outputs.iter().all(|item| item.value.is_none()));
}

#[test]
fn missing_facets_are_missing_not_zero() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::White,
        json!({"n_params": 5}),
    );
    let result = evaluate(&structural_computation(vec![model])).unwrap();
    // 缺 modules 的支路如实 missing；有 n_params 的另一条支路仍然可答。
    assert_eq!(result.status, ComputeStatus::Partial);
    assert_eq!(result.outputs[0].status, BackendStatus::Missing);
    assert_eq!(result.outputs[1].value, Some(json!(5)));
    assert!(result.outputs[0]
        .reason
        .as_deref()
        .unwrap_or_default()
        .contains("没有声明 facet"));
}

#[test]
fn facet_units_are_types_not_hints() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::Grey,
        json!({"n_params": {"value": 12, "unit": "byte"}}),
    );
    let result = evaluate(&structural_computation(vec![model])).unwrap();
    assert_eq!(result.status, ComputeStatus::Error);
    assert!(result.outputs.iter().any(|item| item
        .reason
        .as_deref()
        .unwrap_or_default()
        .contains("单位")));
}

#[test]
fn has_reports_declared_presence_only() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::White,
        json!({"modules": []}),
    );
    let mut params = Map::new();
    params.insert("facet".to_string(), json!("modules"));
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "has".to_string(),
        inputs: Vec::new(),
        objects: vec![model],
        nodes: vec![node(
            "n0",
            "atlas.object.has",
            vec![arg_object("model", "m")],
            params,
            Unit::Boolean,
            "present",
        )],
        outputs: vec![output(
            "o0",
            "n0",
            "present",
            "model.has_modules",
            Unit::Boolean,
        )],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok);
    assert_eq!(result.outputs[0].value, Some(json!(true)));
}

#[test]
fn declared_reach_is_a_composable_share() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::White,
        json!({"modules": ["a", "b", "c"]}),
    );
    let variable = object(
        "a",
        crate::identity::ObjectKind::Variable,
        crate::identity::Visibility::White,
        json!({"targets": ["b", "c", "d", "c"]}),
    );
    let mut model_params = Map::new();
    model_params.insert("facet".to_string(), json!("modules"));
    let mut target_params = Map::new();
    target_params.insert("facet".to_string(), json!("targets"));
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "reach".to_string(),
        inputs: Vec::new(),
        objects: vec![model, variable],
        nodes: vec![
            node(
                "m0",
                "atlas.object.facet",
                vec![arg_object("model", "m")],
                model_params,
                Unit::from_name("module"),
                "modules",
            ),
            node(
                "a0",
                "atlas.object.facet",
                vec![arg_object("variable", "a")],
                target_params,
                Unit::from_name("module"),
                "targets",
            ),
            node(
                "overlap",
                "atlas.overlap_count",
                vec![
                    arg_node("left", "m0", "modules"),
                    arg_node("right", "a0", "targets"),
                ],
                Map::new(),
                Unit::Count,
                "count",
            ),
            node(
                "targets",
                "atlas.length",
                vec![arg_node("items", "a0", "targets")],
                Map::new(),
                Unit::Count,
                "count",
            ),
            node(
                "share",
                "atlas.ratio",
                vec![
                    arg_node("x", "overlap", "count"),
                    arg_node("y", "targets", "count"),
                ],
                Map::new(),
                Unit::Ratio,
                "ratio",
            ),
        ],
        outputs: vec![output(
            "o0",
            "share",
            "ratio",
            "variable.declared_reach",
            Unit::Ratio,
        )],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(0.5)));
}

