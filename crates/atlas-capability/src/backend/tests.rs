use super::*;

fn request() -> BackendRouteRequest {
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
        computed_so_far: vec![ComputedArtifact {
            artifact: "session:partial".into(),
            status: "ready".into(),
        }],
        blocked_plan: Some("plan:q1".into()),
        provenance: BackendRouteProvenance {
            code_version: "v1".into(),
            catalog_digest: "sha256:abc".into(),
            environment: "cpu".into(),
        },
        meta: Map::new(),
    }
}

fn row(status: &str, evidence: &str, grade: &str) -> ExecutabilityRow {
    ExecutabilityRow {
        code_version: "v1".into(),
        catalog_digest: "sha256:abc".into(),
        environment: "cpu".into(),
        provider: "hf-worker".into(),
        operation: "attention.probe".into(),
        surfaces: vec!["activations".into()],
        produces: vec!["atlas.value.activations/1".into()],
        estimators: Vec::new(),
        evidence_grade: grade.into(),
        status: status.into(),
        evidence: evidence.into(),
        cost: BTreeMap::from([("seconds".into(), 2.0)]),
        meta: Map::new(),
    }
}

fn map(rows: Vec<ExecutabilityRow>) -> ExecutabilityMap {
    ExecutabilityMap {
        schema: SCHEMA_EXECUTABILITY_MAP.into(),
        rows,
        meta: Map::new(),
    }
}

#[test]
fn answerable_route_still_requires_approval_and_never_executes() {
    let resolution = resolve_backend(
        &request(),
        &map(vec![row(STATUS_ANSWERABLE, "receipt:1", "real_evidence")]),
    );
    assert_eq!(resolution.status, STATUS_ANSWERABLE);
    assert!(resolution.uncovered.is_empty());
    assert!(resolution.approval_required);
    assert!(!resolution.executed);
    assert!(resolution
        .proposals
        .iter()
        .all(|proposal| proposal.approval == "required" && !proposal.executed));
}

#[test]
fn needs_backend_is_not_upgraded_without_an_answerable_row() {
    let resolution = resolve_backend(
        &request(),
        &map(vec![row(STATUS_PARTIAL, "receipt:1", "L1")]),
    );
    assert_eq!(resolution.status, STATUS_NEEDS_BACKEND);
    assert!(resolution.uncovered.is_empty());
    assert!(resolution
        .proposals
        .iter()
        .all(|proposal| proposal.status != STATUS_ANSWERABLE));
    assert!(!resolution.executed);
}

#[test]
fn empty_need_can_only_be_undetermined() {
    let mut request = request();
    request.missing.clear();
    let resolution = resolve_backend(&request, &map(Vec::new()));
    assert_eq!(resolution.status, STATUS_UNDETERMINED);
    assert!(resolution.gaps.iter().any(|gap| gap.kind == "no_backend_need"));
}

#[test]
fn rows_without_receipts_force_undetermined() {
    let resolution = resolve_backend(
        &request(),
        &map(vec![row(STATUS_ANSWERABLE, "", "real_evidence")]),
    );
    assert_eq!(resolution.status, STATUS_UNDETERMINED);
    assert!(resolution.gaps.iter().any(|gap| gap.kind == "missing_evidence"));
    assert!(resolution.proposals.is_empty());
}

#[test]
fn evidence_ceiling_cannot_jump_a_level() {
    let resolution = resolve_backend(
        &request(),
        &map(vec![row(STATUS_ANSWERABLE, "receipt:1", "L1")]),
    );
    assert_eq!(resolution.status, STATUS_PARTIAL);
    assert!(resolution
        .gaps
        .iter()
        .any(|gap| gap.kind == "evidence_below_requirement"));
}

#[test]
fn version_mismatch_rows_are_ignored() {
    let mut other = row(STATUS_ANSWERABLE, "receipt:1", "real_evidence");
    other.code_version = "v2".into();
    let resolution = resolve_backend(&request(), &map(vec![other]));
    assert_eq!(resolution.status, STATUS_NEEDS_BACKEND);
    assert_eq!(resolution.uncovered.len(), 2);
}

#[test]
fn request_honesty_requires_all_groups() {
    let mut request = request();
    request.computed_so_far.clear();
    assert!(backend_request_violations(&request).is_empty());
    request.provenance.code_version.clear();
    assert!(backend_request_violations(&request)
        .iter()
        .any(|message| message.contains("provenance")));
}
