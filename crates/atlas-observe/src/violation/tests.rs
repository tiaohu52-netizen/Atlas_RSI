use super::*;

#[test]
fn serializes_as_structured_fields() {
    let violation = Violation::new("observe.id", "plan.id", "为空");
    let value = serde_json::to_value(&violation).unwrap();
    assert_eq!(value["code"], "observe.id");
    assert_eq!(value["subject"], "plan.id");
    assert_eq!(value["message"], "为空");
}
