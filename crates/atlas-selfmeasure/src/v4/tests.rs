use super::*;
use crate::PlanBudget;

fn v3() -> DeclarationV3 {
    DeclarationV3 {
        schema: SCHEMA_DECLARATION_V3.to_string(),
        model: "m".to_string(),
        pathways: Vec::new(),
        observables: vec![ObservableQuantity {
            quantity: "attn.entropy".to_string(),
            path: "attention-like:L".to_string(),
            computes: "entropy".to_string(),
            unit: Unit::from_name("bits"),
            axis: vec!["head".to_string()],
            estimator: "entropy".to_string(),
            scope: atlas_core::Scope::Train,
            depends_on: Vec::new(),
        }],
    }
}

#[test]
fn v3_upgrades_without_changing_plan_semantics() {
    let declaration = DeclarationV4::from_v3(&v3());
    assert!(declaration.is_v4());
    let report = plan_v4(&declaration, &PlanBudget::default());
    assert_eq!(report.n_ready, 0, "没有通路时计划项只能是 missing");
    assert_eq!(report.n_missing, 1);
}

#[test]
fn space_nodes_become_matchable_pathways() {
    let mut declaration = DeclarationV4::from_v3(&v3());
    declaration.observables[0].path = "m.layers.0.block".to_string();
    declaration.space = Some(atlas_space::ModelSpace {
        schema: atlas_space::SCHEMA_MODEL_SPACE.to_string(),
        model: atlas_space::ModelIdentity {
            id: "m".to_string(),
            family: String::new(),
            architecture: String::new(),
            n_parameters: None,
            dtype: None,
            declared_by: "test".to_string(),
            meta: serde_json::Map::new(),
        },
        nodes: vec![atlas_space::SpaceNode {
            id: "m.layers.0.block".to_string(),
            kind: OpenName::new("custom-block"),
            role: None,
            layer: Some(0),
            module: None,
            shape: vec![],
            dtype: None,
            meta: serde_json::Map::new(),
        }],
        edges: vec![],
        parameters: vec![],
        vectors: vec![],
        variables: vec![],
        conditions: vec![],
        ideals: vec![],
        trajectories: vec![],
        projections: vec![],
        backends: vec![],
        capabilities: vec![],
        units: vec![],
        meta: serde_json::Map::new(),
    });
    let report = plan_v4(&declaration, &PlanBudget::default());
    assert_eq!(report.n_ready, 1, "空间节点应被转写成可匹配通路");
    assert_eq!(
        report.items[0].pathway_id.as_deref(),
        Some("m.layers.0.block")
    );
}

#[test]
fn unknown_schema_is_rejected_explicitly() {
    let value = serde_json::json!({"schema": "atlas.declaration/9"});
    let err = DeclarationV4::from_json_value(&value).unwrap_err();
    assert!(matches!(err, PlanError::UnsupportedSchema { .. }));
}

#[test]
fn dangling_variable_reference_is_reported() {
    let mut declaration = DeclarationV4::from_v3(&v3());
    declaration.variables.push("lora".to_string());
    let violations = declaration.reference_violations();
    assert!(violations.iter().any(|message| message.contains("lora")));
}

#[test]
fn measurements_without_values_are_reported_not_zeroed() {
    let mut declaration = DeclarationV4::from_v3(&v3());
    declaration.measurements.push(MeasurementDecl {
        id: "m0".to_string(),
        quantity: "attn.entropy".to_string(),
        pathway: "p0".to_string(),
        condition: None,
        variable: None,
        unit: Unit::Nll,
        caliber: None,
        value: None,
        digest: None,
    });
    assert!(declaration.provided_measurements().is_empty());
    assert!(declaration
        .reference_violations()
        .iter()
        .any(|message| message.contains("没有真实值")));
}
