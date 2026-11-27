use super::*;

fn fixture() -> LabRequest {
    serde_json::from_str(include_str!(
        "../../../../../fixtures/specimen_lab/request.json"
    ))
    .unwrap()
}

#[test]
fn one_lab_request_replays_theory_use_answers_and_the_instrument() {
    let value = run(&fixture()).unwrap();
    assert_eq!(value.schema, SCHEMA_SPECIMEN_LAB_REPORT);
    assert!(value
        .records
        .iter()
        .any(|record| record.formula_uses.iter().any(|u| u.evaluated)));
    let mut saved: LabReport =
        serde_json::from_slice(&serde_json::to_vec(&value).unwrap()).unwrap();
    assert!(violations(&saved).is_empty());
    saved.records[0].trials.clear();
    assert!(!violations(&saved).is_empty());
}

#[test]
fn renamed_cases_cannot_reuse_a_development_condition_for_final_evaluation() {
    let mut request = fixture();
    let mut copied = request.cases[0].clone();
    copied.split = Split::Sealed;
    copied.case_id.push_str("-pseudoreplicate");
    request.cases.push(copied);
    assert!(run(&request).unwrap_err().contains("重复入样"));
}
