use super::*;

#[test]
fn known_names_are_stable_on_the_wire() {
    assert_eq!(serde_json::to_string(&Unit::Nll).unwrap(), "\"nll\"");
    assert_eq!(
        serde_json::to_string(&Scope::NotApplicable).unwrap(),
        "\"n/a\""
    );
    assert_eq!(serde_json::to_string(&DType::Bf16).unwrap(), "\"bf16\"");
}

#[test]
fn unknown_names_are_preserved_not_collapsed() {
    let dtype: DType = serde_json::from_str("\"f8_e4m3\"").unwrap();
    assert_eq!(dtype.as_str(), "f8_e4m3");
    assert!(dtype.is_open());
    assert_eq!(dtype.byte_len(), None);
    let round = serde_json::to_string(&dtype).unwrap();
    assert_eq!(round, "\"f8_e4m3\"");
}

#[test]
fn unknown_scopes_and_units_round_trip() {
    let scope: Scope = serde_json::from_str("\"corpus:en_general\"").unwrap();
    assert_eq!(scope.as_str(), "corpus:en_general");
    let unit: Unit = serde_json::from_str("\"bits_per_token\"").unwrap();
    assert_eq!(unit.as_str(), "bits_per_token");
    assert_eq!(
        serde_json::from_str::<Unit>(&serde_json::to_string(&unit).unwrap()).unwrap(),
        unit
    );
}

#[test]
fn open_enums_do_not_require_known_values_in_schema() {
    let schema = serde_json::to_value(schemars::schema_for!(Unit)).unwrap();
    let text = schema.to_string();
    assert!(text.contains("\"string\""), "开放词表的 schema 应为 string");
    assert!(!text.contains("\"nll\""), "schema 不应封闭已知取值");
}
