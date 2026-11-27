use super::*;
use atlas_capability::{
    BackendGap, BackendRouteProvenance, BackendRouteRequest, BackendUnlocks, ExecutabilityMap,
    ExecutabilityRow, SCHEMA_BACKEND_ROUTE_REQUEST,
};
use std::collections::BTreeMap;

fn backend_request() -> BackendRouteRequest {
    BackendRouteRequest {
        schema: SCHEMA_BACKEND_ROUTE_REQUEST.into(),
        id: "q1".into(),
        missing: vec![
            BackendGap {
                kind: "schema".into(),
                id: "atlas.value.activations/1".into(),
                required_by: vec!["attention.probe".into()],
            },
            BackendGap {
                kind: "surface".into(),
                id: "activations".into(),
                required_by: vec!["attention.probe".into()],
            },
        ],
        unlocks: BackendUnlocks {
            target_schemas: vec!["atlas.value.patch/1".into()],
            evidence_ceiling: "real_evidence".into(),
        },
        computed_so_far: Vec::new(),
        blocked_plan: None,
        provenance: BackendRouteProvenance {
            code_version: "v1".into(),
            catalog_digest: "sha256:abc".into(),
            environment: "cpu".into(),
        },
        meta: serde_json::Map::new(),
    }
}

fn backend_map() -> ExecutabilityMap {
    ExecutabilityMap {
        schema: SCHEMA_EXECUTABILITY_MAP.into(),
        rows: vec![ExecutabilityRow {
            code_version: "v1".into(),
            catalog_digest: "sha256:abc".into(),
            environment: "cpu".into(),
            provider: "hf-worker".into(),
            operation: "attention.probe".into(),
            surfaces: vec!["activations".into()],
            produces: vec!["atlas.value.activations/1".into()],
            estimators: Vec::new(),
            evidence_grade: "real_evidence".into(),
            status: STATUS_ANSWERABLE.into(),
            evidence: "receipt:1".into(),
            cost: BTreeMap::from([("seconds".into(), 2.0)]),
            meta: serde_json::Map::new(),
        }],
        meta: serde_json::Map::new(),
    }
}

fn resolution_value() -> serde_json::Value {
    serde_json::to_value(resolve_backend(&backend_request(), &backend_map()))
        .expect("resolution serializes")
}

#[test]
fn replayed_backend_resolution_passes() {
    assert!(check_backend_route_sound(&resolution_value()).is_empty());
}

#[test]
fn backend_resolution_cannot_be_upgraded_without_a_row() {
    let mut value = resolution_value();
    value["status"] = serde_json::json!(STATUS_ANSWERABLE);
    value["map"]["rows"].as_array_mut().unwrap().clear();
    let text = check_backend_route_sound(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("与重放"), "{text}");
}

#[test]
fn backend_resolution_cannot_claim_execution() {
    let mut value = resolution_value();
    value["executed"] = serde_json::json!(true);
    let text = check_backend_route_sound(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("executed 必须为 false"), "{text}");
}

#[test]
fn backend_rows_must_point_back_to_a_receipt() {
    let mut value = resolution_value();
    value["map"]["rows"][0]["evidence"] = serde_json::json!("");
    let text = check_backend_route_sound(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("evidence 不能为空"), "{text}");
}
