use super::*;
use crate::contract::{
ComponentProtocol,
    BackendCapability, BackendRequest, BackendResult, BackendStatus, ModelRef, RequestIdentity,
    RequestProvenance, TransportDecl,
};
use atlas_core::{OpenName, Unit};

fn manifest() -> BackendManifest {
    BackendManifest {
            protocol: ComponentProtocol::default(),
        schema: SCHEMA_BACKEND.to_string(),
        id: "b".to_string(),
        kind: OpenName::new("python"),
        available: None,
        transport: TransportDecl {
            command: vec!["true".to_string()],
            ..TransportDecl::default()
        },
        capabilities: vec![BackendCapability {
            protocol: ComponentProtocol::default(),
            quantity: "q".to_string(),
            pathways: vec![],
            units: vec![Unit::Count],
            required_parameters: vec![],
            models: vec![],
            corpora: vec![],
            meta: serde_json::Map::new(),
        }],
        models: vec![],
        corpora: vec![],
        limits: serde_json::Map::new(),
        provenance: serde_json::Map::new(),
        meta: serde_json::Map::new(),
    }
}

fn request() -> BackendRequest {
    BackendRequest {
        protocol: ComponentProtocol::default(),
        schema: SCHEMA_BACKEND_REQUEST.to_string(),
        backend: "b".to_string(),
        quantity: "q".to_string(),
        pathway: String::new(),
        model: ModelRef {
            id: "m".to_string(),
            uri: None,
            format: None,
            meta: serde_json::Map::new(),
        },
        corpus: None,
        unit: None,
        seed: None,
        steps: None,
        params: serde_json::Map::new(),
        provenance: RequestProvenance::default(),
        meta: serde_json::Map::new(),
    }
}

fn identity() -> RequestIdentity {
    RequestIdentity {
        backend: "b".to_string(),
        quantity: "q".to_string(),
        pathway: String::new(),
        model: "m".to_string(),
        corpus: None,
    }
}

#[test]
fn manifest_rejects_exec_without_command_and_empty_capabilities() {
    let mut broken = manifest();
    broken.transport.command.clear();
    broken.capabilities.clear();
    let violations = broken.violations();
    assert!(violations.iter().any(|item| item.contains("command 为空")));
    assert!(violations
        .iter()
        .any(|item| item.contains("capabilities 为空")));
}

#[test]
fn request_requires_quantity_and_model() {
    let mut broken = request();
    broken.quantity.clear();
    broken.model.id.clear();
    let violations = broken.violations();
    assert!(violations.iter().any(|item| item.contains("quantity")));
    assert!(violations.iter().any(|item| item.contains("model.id")));
}

#[test]
fn ok_requires_value_and_unit() {
    let result = BackendResult {
    protocol: ComponentProtocol::default(),
        schema: SCHEMA_BACKEND_RESULT.to_string(),
        identity: identity(),
        status: BackendStatus::Ok,
        value: None,
        unit: None,
        reason: None,
        provenance: Default::default(),
        meta: serde_json::Map::new(),
    };
    let violations = result.violations();
    assert!(violations.iter().any(|item| item.contains("value 缺失")));
    assert!(violations.iter().any(|item| item.contains("unit 缺失")));
}

#[test]
fn non_ok_must_not_carry_a_value() {
    let result = BackendResult {
    protocol: ComponentProtocol::default(),
        schema: SCHEMA_BACKEND_RESULT.to_string(),
        identity: identity(),
        status: BackendStatus::Missing,
        value: Some(serde_json::json!(1)),
        unit: None,
        reason: Some("模型没有提供该值".to_string()),
        provenance: Default::default(),
        meta: serde_json::Map::new(),
    };
    let violations = result.violations();
    assert!(violations.iter().any(|item| item.contains("带了 value")));
}

#[test]
fn ok_unit_must_match_the_requested_unit() {
    let result = BackendResult {
    protocol: ComponentProtocol::default(),
        schema: SCHEMA_BACKEND_RESULT.to_string(),
        identity: identity(),
        status: BackendStatus::Ok,
        value: Some(serde_json::json!(1)),
        unit: Some(Unit::Nll),
        reason: None,
        provenance: Default::default(),
        meta: serde_json::Map::new(),
    };
    let mut wanted = request();
    wanted.unit = Some(Unit::Count);
    let violations = result.violations_against(&wanted);
    assert!(violations.iter().any(|item| item.contains("unit")));
}

#[test]
fn identity_must_match_the_request() {
    let mut result = BackendResult {
    protocol: ComponentProtocol::default(),
        schema: SCHEMA_BACKEND_RESULT.to_string(),
        identity: identity(),
        status: BackendStatus::Ok,
        value: Some(serde_json::json!(1)),
        unit: Some(Unit::Count),
        reason: None,
        provenance: Default::default(),
        meta: serde_json::Map::new(),
    };
    result.identity.quantity = "other".to_string();
    let violations = result.violations_against(&request());
    assert!(violations
        .iter()
        .any(|item| item.contains("identity.quantity")));
}
