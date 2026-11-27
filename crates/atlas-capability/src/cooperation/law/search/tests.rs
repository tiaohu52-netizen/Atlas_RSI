use super::*;
use crate::alternatives::{enumerate, enumerate_with_held, AlternativeSearch};
use crate::artifacts::ArtifactRef;
use crate::cooperation::{
    CooperationMode, CooperationReport, CooperationRequest, SCHEMA_COOPERATION_REPORT,
    SCHEMA_COOPERATION_REQUEST,
};
use std::collections::BTreeMap;

fn artifact(schema: &str) -> ArtifactRef {
    ArtifactRef {
        schema: schema.into(),
        kind: "fixture".into(),
        level: "L2".into(),
        precision: None,
        digest: format!("sha256:{}", "a".repeat(64)),
        id: "run-1".into(),
    }
}

fn request(held: BTreeMap<String, ArtifactRef>) -> CooperationRequest {
    CooperationRequest {
        schema: SCHEMA_COOPERATION_REQUEST.into(),
        mode: CooperationMode::Discover,
        inputs: BTreeMap::new(),
        held_inputs: held,
        targets: vec!["goal".into()],
        max_solves: 0,
        max_routes: 2,
        omit_operations: Vec::new(),
    }
}

fn report_for(request: CooperationRequest, search: AlternativeSearch) -> CooperationReport {
    CooperationReport {
        schema: SCHEMA_COOPERATION_REPORT.into(),
        request,
        catalog_digest: "fixture".into(),
        search,
        routes: Vec::new(),
        execution: None,
        report_digest: String::new(),
    }
}

#[test]
fn held_inputs_are_accounted_as_already_held_by_the_request_law() {
    let held = BTreeMap::from([("held_ref".to_string(), artifact("goal"))]);
    let target = vec!["goal".to_string()];

    let without = enumerate(&[], &[], &target, &[], 0, 2).unwrap();
    let mut errors = Vec::new();
    check(&report_for(request(held.clone()), without), &mut errors);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("already_held differs from the request")),
        "{errors:?}"
    );

    let with = enumerate_with_held(&[], &[], &held, &target, &[], 0, 2).unwrap();
    let mut errors = Vec::new();
    check(&report_for(request(held), with), &mut errors);
    assert!(errors.is_empty(), "{errors:?}");
}
