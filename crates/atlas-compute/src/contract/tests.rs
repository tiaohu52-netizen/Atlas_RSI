use super::*;

fn result(status: BackendStatus, value: Option<Value>) -> OutputResult {
    OutputResult {
        id: "o".to_string(),
        quantity: "q".to_string(),
        pathway: String::new(),
        scope: Scope::NotApplicable,
        unit: Some(Unit::Count),
        estimator: "e".to_string(),
        model: None,
        corpus: None,
        condition: None,
        variable: None,
        task: None,
        frame: None,
        level: crate::identity::Level::L2,
        reference: None,
        uncertainty: None,
        undetermined: None,
        derivation: None,
        status: status.clone(),
        value,
        kind: crate::value::ValueKind::Point,
        values: Vec::new(),
        min: None,
        max: None,
        reason: if status.is_ok() {
            None
        } else {
            Some("原因".to_string())
        },
        meta: Map::new(),
    }
}

#[test]
fn status_precedence_is_total() {
    let ok = result(BackendStatus::Ok, Some(Value::from(1)));
    let missing = result(BackendStatus::Missing, None);
    let needs = result(BackendStatus::NeedsBackend, None);
    let error = result(BackendStatus::Error, None);

    assert_eq!(
        ComputationResult::status_of(std::slice::from_ref(&ok)),
        ComputeStatus::Ok
    );
    let unknown = result(BackendStatus::from_name("weird"), None);
    assert_eq!(
        ComputationResult::status_of(&[ok.clone(), unknown]),
        ComputeStatus::Error
    );
    assert_eq!(
        ComputationResult::status_of(&[ok.clone(), missing.clone()]),
        ComputeStatus::Partial
    );
    assert_eq!(
        ComputationResult::status_of(&[missing.clone(), needs.clone()]),
        ComputeStatus::NeedsBackend
    );
    assert_eq!(
        ComputationResult::status_of(&[missing, error, needs]),
        ComputeStatus::Error
    );
    assert_eq!(ComputationResult::status_of(&[]), ComputeStatus::Missing);
}

#[test]
fn open_vocabularies_are_strings_in_schema() {
    let schema = serde_json::to_value(schemars::schema_for!(Computation)).unwrap();
    let text = schema.to_string();
    assert!(text.contains("\"op\""));
    assert!(text.contains("\"string\""));
    assert!(!text.contains("\"needs_backend\""));
}
