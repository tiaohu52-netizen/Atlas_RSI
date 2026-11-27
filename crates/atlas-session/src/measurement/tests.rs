use super::*;
use crate::ModelBinding;

fn binding() -> ModelBinding {
    ModelBinding {
        model: "hf:tiny".into(),
        revision: Some("r1".into()),
        fingerprint: Some("sha256:abc".into()),
        adapter: Some("hf".into()),
    }
}

fn artifact(id: &str) -> MeasurementArtifact {
    MeasurementArtifact {
        id: id.into(),
        tap: id.into(),
        status: "observed".into(),
        dtype: "float32".into(),
        shape: vec![1, 4],
        digest: Some("sha256:deadbeef".into()),
        payload_path: None,
        summary: BTreeMap::from([("mean".into(), Value::from(0.5))]),
        meta: BTreeMap::new(),
    }
}

fn session() -> MeasurementSession {
    MeasurementSession {
        schema: SCHEMA_MEASUREMENT_SESSION.into(),
        id: "s1".into(),
        created_at: "2026-11-08T00:00:00Z".into(),
        model: binding(),
        spec: "hf:tiny".into(),
        adapter: "hf".into(),
        input_ids: vec![1, 2, 3, 4],
        input_digest: "sha256:input".into(),
        capture_digest: "sha256:capture".into(),
        device: "cpu".into(),
        dtype: "float32".into(),
        seed: None,
        forwards: 1,
        kind: "forward".into(),
        status: "ready".into(),
        artifacts: vec![artifact("a"), artifact("b")],
        meta: Map::new(),
    }
}

#[test]
fn valid_session_and_plan_pass() {
    let session = session();
    assert!(session_violations(&session).is_empty());
    let plan = MeasurementPlan {
        schema: SCHEMA_MEASUREMENT_PLAN.into(),
        id: "p1".into(),
        session: "s1".into(),
        steps: vec![
            MeasurementStep {
                id: "one".into(),
                operation: "check.artifact".into(),
                inputs: BTreeMap::from([("artifact".into(), "artifact:a".into())]),
                output_schema: "atlas.check_report/1".into(),
                semantic_key: String::new(),
                effect: "read".into(),
            },
            MeasurementStep {
                id: "two".into(),
                operation: "check.artifact".into(),
                inputs: BTreeMap::from([(
                    "artifact".into(),
                    "artifact:b#/summary/mean".into(),
                )]),
                output_schema: "atlas.check_report/1".into(),
                semantic_key: String::new(),
                effect: "read".into(),
            },
        ],
        roots: vec!["one".into(), "two".into()],
    };
    assert!(plan_violations(&plan, Some(&session)).is_empty());
}

#[test]
fn missing_artifact_and_cycle_are_reported() {
    let session = session();
    let plan = MeasurementPlan {
        schema: SCHEMA_MEASUREMENT_PLAN.into(),
        id: "p1".into(),
        session: "s1".into(),
        steps: vec![
            MeasurementStep {
                id: "one".into(),
                operation: "check.artifact".into(),
                inputs: BTreeMap::from([("artifact".into(), "artifact:nope".into())]),
                output_schema: "atlas.check_report/1".into(),
                semantic_key: String::new(),
                effect: "read".into(),
            },
            MeasurementStep {
                id: "two".into(),
                operation: "check.artifact".into(),
                inputs: BTreeMap::from([("artifact".into(), "cell:one".into())]),
                output_schema: "atlas.check_report/1".into(),
                semantic_key: String::new(),
                effect: "read".into(),
            },
        ],
        roots: vec!["two".into()],
    };
    let errors = plan_violations(&plan, Some(&session));
    assert!(errors.iter().any(|error| error.contains("unknown artifact")));
    let cyclic = MeasurementPlan {
        schema: SCHEMA_MEASUREMENT_PLAN.into(),
        id: "p2".into(),
        session: "s1".into(),
        steps: vec![
            MeasurementStep {
                id: "one".into(),
                operation: "x".into(),
                inputs: BTreeMap::from([("x".into(), "cell:two".into())]),
                output_schema: "x/1".into(),
                semantic_key: String::new(),
                effect: "read".into(),
            },
            MeasurementStep {
                id: "two".into(),
                operation: "x".into(),
                inputs: BTreeMap::from([("x".into(), "cell:one".into())]),
                output_schema: "x/1".into(),
                semantic_key: String::new(),
                effect: "read".into(),
            },
        ],
        roots: vec!["one".into()],
    };
    assert!(plan_violations(&cyclic, Some(&session))
        .iter()
        .any(|error| error.contains("cycle")));
}

#[test]
fn source_parser_is_strict() {
    assert!(matches!(
        parse_source("artifact:a#/summary/mean"),
        Ok(MeasurementSource::Artifact { id: "a", pointer: Some("/summary/mean") })
    ));
    assert!(parse_source("artifact:").is_err());
    assert!(parse_source("artifact:a#summary").is_err());
    assert!(parse_source("cell:").is_err());
    assert!(parse_source("inline:").is_err());
    assert!(parse_source("global:x").is_err());
}

#[test]
fn forward_session_rejects_a_second_forward() {
    let mut session = session();
    session.forwards = 2;
    assert!(session_violations(&session)
        .iter()
        .any(|error| error.contains("at most one")));
}

#[test]
fn ensemble_select_must_name_a_ready_member() {
    let member = |step: &str, value: Option<Value>| EnsembleMember {
        step: step.into(),
        operation: "check.artifact".into(),
        status: if value.is_some() { "ready".into() } else { "error".into() },
        output_schema: "atlas.check_report/1".into(),
        value,
    };
    let members = vec![member("a", Some(Value::from(1))), member("b", None)];
    let record = MeasurementEnsemble {
        schema: SCHEMA_MEASUREMENT_ENSEMBLE.into(),
        id: "e1".into(),
        session: "s1".into(),
        plan: "p1".into(),
        output_schema: "atlas.check_report/1".into(),
        policy: "record".into(),
        selected: None,
        value: None,
        members: members.clone(),
        complete: false,
        meta: Map::new(),
    };
    assert!(ensemble_violations(&record).is_empty());
    let select = MeasurementEnsemble {
        policy: "select".into(),
        selected: Some("b".into()),
        value: None,
        ..record
    };
    assert!(ensemble_violations(&select)
        .iter()
        .any(|error| error.contains("not ready")));
}
