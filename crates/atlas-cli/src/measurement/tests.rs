use super::*;
use atlas_session::measurement::MeasurementArtifact;
use atlas_session::measurement::READ_EFFECT;
use serde_json::Map;

fn session() -> MeasurementSession {
    MeasurementSession {
        schema: "atlas.measurement_session/1".into(),
        id: "s1".into(),
        created_at: "2026-11-08T00:00:00Z".into(),
        model: atlas_session::ModelBinding {
            model: "synth:dense".into(),
            revision: None,
            fingerprint: Some("sha256:fixture".into()),
            adapter: Some("synth".into()),
        },
        spec: "synth:dense".into(),
        adapter: "synth".into(),
        input_ids: vec![1, 2, 3],
        input_digest: "sha256:in".into(),
        capture_digest: "sha256:cap".into(),
        device: "cpu".into(),
        dtype: "float32".into(),
        seed: None,
        forwards: 1,
        kind: "forward".into(),
        status: "ready".into(),
        artifacts: vec![MeasurementArtifact {
            id: "a".into(),
            tap: "a".into(),
            status: "observed".into(),
            dtype: "float32".into(),
            shape: vec![1, 3, 8],
            digest: Some("sha256:deadbeef".into()),
            payload_path: None,
            summary: BTreeMap::from([("mean".into(), Value::from(0.5))]),
            meta: BTreeMap::new(),
        }],
        meta: Map::new(),
    }
}

#[test]
fn topological_order_rejects_cycles_and_unknown_cells() {
    let plan = MeasurementPlan {
        schema: "atlas.measurement_plan/1".into(),
        id: "p".into(),
        session: "s1".into(),
        steps: vec![MeasurementStep {
            id: "one".into(),
            operation: "check.artifact".into(),
            inputs: BTreeMap::from([("artifact".into(), "cell:two".into())]),
            output_schema: "atlas.check_report/1".into(),
            semantic_key: String::new(),
            effect: READ_EFFECT.into(),
        }],
        roots: vec!["one".into()],
    };
    assert!(topological_order(&plan).is_err());
}

#[test]
fn session_binds_typed_inputs_by_schema() {
    let session = session();
    let number = input_from_session(&session, "atlas.value.number/1")
        .unwrap()
        .unwrap();
    assert_eq!(number.schema, "atlas.value.number/1");
    assert_eq!(number.value, Value::from(0.5));
    let json = input_from_session(&session, "atlas.value.json/1")
        .unwrap()
        .unwrap();
    assert_eq!(json.schema, "atlas.value.json/1");
    assert_eq!(json.value["id"], Value::from("a"));
    assert!(input_from_session(&session, "atlas.selfmeasure_declaration/1")
        .unwrap()
        .is_none());
    let mut blocked = session.clone();
    blocked.artifacts[0].status = "missing".into();
    assert!(input_from_session(&blocked, "atlas.value.number/1")
        .unwrap()
        .is_none());
    let mut declared = session.clone();
    declared.artifacts[0].meta.insert(
        "schemas".into(),
        Value::Array(vec![Value::from("atlas.value.number/1")]),
    );
    let number = input_from_session(&declared, "atlas.value.number/1")
        .unwrap()
        .unwrap();
    assert_eq!(number.value, Value::from(0.5));
    assert!(session_input_schemas(&declared).contains("atlas.value.number/1"));
}

#[test]
fn explicit_artifact_bindings_require_observed_and_a_pointer() {
    let session = session();
    let bound = input_from_artifact_source(
        &session,
        "artifact:a#/summary/mean",
        "atlas.value.number/1",
    )
    .unwrap();
    assert_eq!(bound.value, Value::from(0.5));
    let pointer =
        input_from_artifact_source(&session, "artifact:a#/nope", "atlas.value.json/1")
            .unwrap_err();
    assert!(pointer.contains("pointer"), "{pointer}");
    let non_artifact =
        input_from_artifact_source(&session, "cell:a", "atlas.value.json/1").unwrap_err();
    assert!(non_artifact.contains("artifact:<id>"), "{non_artifact}");
    let mut blocked = session.clone();
    blocked.artifacts[0].status = "missing".into();
    let error =
        input_from_artifact_source(&blocked, "artifact:a", "atlas.value.json/1").unwrap_err();
    assert!(error.contains("missing"), "{error}");
}

#[test]
fn multiple_candidates_require_explicit_binding() {
    let mut session = session();
    session.artifacts[0]
        .summary
        .insert("norm".into(), Value::from(2.0));
    let error = input_from_session(&session, "atlas.value.number/1").unwrap_err();
    assert!(error.contains("2 candidate"), "{error}");
    assert!(error.contains("artifact:a#/summary/mean"), "{error}");
    assert!(error.contains("artifact:a#/summary/norm"), "{error}");
    assert!(input_from_session(&session, "atlas.value.json/1")
        .unwrap()
        .is_some());

    let mut second = session.clone();
    let mut artifact = second.artifacts[0].clone();
    artifact.id = "b".into();
    artifact.tap = "b".into();
    second.artifacts.push(artifact);
    let error = input_from_session(&second, "atlas.value.json/1").unwrap_err();
    assert!(error.contains("2 candidate"), "{error}");
}

#[test]
fn route_marks_scalar_summary_as_satisfiable() {
    let session = session();
    assert!(session_can_satisfy(&session, "atlas.value.number/1"));
    assert!(session_can_satisfy(&session, "atlas.value.json/1"));
    assert!(!session_can_satisfy(&session, "atlas.selfmeasure_declaration/1"));
}

fn policy_operation() -> Operation {
    Operation {
        id: "fixture.op".into(),
        component: "fixture".into(),
        version: "1".into(),
        inputs: vec![atlas_assembly::Port {
            name: "artifact".into(),
            schema: "atlas.value.json/1".into(),
            description: String::new(),
            required: true,
        }],
        constraints: Vec::new(),
        output: atlas_assembly::Port {
            name: "report".into(),
            schema: "atlas.check_report/1".into(),
            description: String::new(),
            required: true,
        },
        deterministic: true,
        read_only: true,
        availability: Availability::Ready,
        missing: None,
    }
}

#[test]
fn auto_execution_policy_rejects_unsafe_operations() {
    let mut operation = policy_operation();
    assert!(policy_rejection(&operation).is_none());

    operation.read_only = false;
    let (status, reason) = policy_rejection(&operation).unwrap();
    assert_eq!(status, "action_rejected");
    assert!(reason.contains("not read-only"), "{reason}");

    operation.read_only = true;
    operation.deterministic = false;
    let (status, _) = policy_rejection(&operation).unwrap();
    assert_eq!(status, "nondeterministic_rejected");

    operation.deterministic = true;
    operation.availability = Availability::Unavailable;
    operation.missing = Some("feature gated".into());
    let (status, reason) = policy_rejection(&operation).unwrap();
    assert_eq!(status, "unavailable");
    assert!(reason.contains("feature gated"), "{reason}");
}
