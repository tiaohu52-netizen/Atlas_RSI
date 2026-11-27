use super::*;
use crate::{
    ConditionDecl, IdealDecl, ModelIdentity, ParameterSlice, ProjectionDecl, SpaceNode,
    VariableDecl,
};
use atlas_core::{OpenName, ValueRef};
use serde_json::Map;

fn identity() -> ModelIdentity {
    ModelIdentity {
 id: "m".to_string(),
        family: String::new(),
        architecture: String::new(),
        n_parameters: None,
        dtype: None,
 declared_by: "test".to_string(),
        meta: Map::new(),
    }
}

fn node(id: &str) -> SpaceNode {
    SpaceNode {
        id: id.to_string(),
        kind: OpenName::new("attention"),
        role: None,
        layer: None,
        module: None,
        shape: vec![],
        dtype: None,
        meta: Map::new(),
    }
}

fn space() -> ModelSpace {
    ModelSpace {
        schema: crate::SCHEMA_MODEL_SPACE.to_string(),
        model: identity(),
        nodes: vec![node("n0")],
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
        meta: Map::new(),
    }
}

#[test]
fn empty_space_is_grounded_but_reports_missing_payloads() {
    let mut s = space();
    s.parameters.push(ParameterSlice {
 id: "p0".to_string(),
 node: Some("n0".to_string()),
        shape: vec![2],
        dtype: Some(atlas_core::DType::Bf16),
        n: Some(2),
        trainable: None,
        frame: None,
        transforms: None,
        value: None,
        digest: None,
        store: None,
        meta: Map::new(),
    });
    let report = diagnose(&s);
    assert!(report.ok);
    assert!(report
        .gaps
        .iter()
        .any(|g| g.id == "p0" && g.status == SpaceStatus::Missing));
}

#[test]
fn dangling_references_are_violations_not_ignored() {
    let mut s = space();
    s.variables.push(VariableDecl {
 id: "a0".to_string(),
        kind: OpenName::new("lora"),
        operator: None,
 targets: vec!["nope".to_string()],
        parameters: Map::new(),
        null: None,
        meta: Map::new(),
    });
    s.projections.push(crate::ProjectionDecl {
 id: "p1".to_string(),
 source: "n0".to_string(),
 target: "missing".to_string(),
 estimator: "cos".to_string(),
        value: None,
        digest: None,
        caliber: None,
        meta: Map::new(),
    });
    let report = diagnose(&s);
    assert!(!report.ok);
    assert!(report.violations.iter().any(|v| v.contains("nope")));
    assert!(report.violations.iter().any(|v| v.contains("missing")));
}

#[test]
fn unknown_dtype_needs_backend_and_is_not_guessed() {
    let mut s = space();
    s.vectors.push(crate::VectorSlice {
 id: "v0".to_string(),
        node: None,
 basis: "hidden".to_string(),
        shape: vec![4],
        dtype: Some(atlas_core::DType::from_name("f8_e4m3")),
        axes: Default::default(),
        frame: None,
        transforms: None,
        value: Some(ValueRef {
            dtype: atlas_core::DType::from_name("f8_e4m3"),
            shape: vec![4],
            data_base64: String::new(),
        }),
        digest: None,
        store: None,
        meta: Map::new(),
    });
    let report = diagnose(&s);
    assert!(report.ok);
    assert!(report
        .gaps
        .iter()
        .any(|g| g.status == SpaceStatus::NeedsBackend && g.id == "v0"));
}

#[test]
fn ideals_and_conditions_without_payload_are_missing() {
    let mut s = space();
    s.ideals.push(crate::IdealDecl {
 id: "ideal0".to_string(),
        kind: OpenName::new("saturated"),
        reference: None,
        value: None,
        digest: None,
        meta: Map::new(),
    });
    s.conditions.push(ConditionDecl {
 id: "d0".to_string(),
        kind: OpenName::new("corpus"),
        source: None,
        rows: None,
        unit: None,
        fields: Map::new(),
        meta: Map::new(),
    });
    let report = diagnose(&s);
    let missing: Vec<&str> = report
        .gaps
        .iter()
        .filter(|g| g.status == SpaceStatus::Missing)
        .map(|g| g.id.as_str())
        .collect();
    assert!(missing.contains(&"ideal0"));
    assert!(missing.contains(&"d0"));
}
