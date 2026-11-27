use super::*;

#[test]
fn every_kind_has_a_schema_and_round_trips_its_id() {
    assert_eq!(SCHEMA_KINDS.len(), SCHEMA_IDS.len());
    for kind in SCHEMA_KINDS {
        assert!(schema_of(kind).is_some(), "{kind} 必须能生成 schema");
        let id = SCHEMA_IDS
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, i)| *i)
            .unwrap();
        assert_eq!(kind_of_schema(id), Some(kind), "{id} 必须能反查回 {kind}");
    }
    assert!(kind_of_schema("atlas.not_a_kind/1").is_none());
}

#[test]
fn contract_schema_is_generated_from_the_rust_type() {
    let schema = schema_of("behavior_contract").expect("behavior_contract schema");
    let id = schema.get("$id").and_then(Value::as_str).unwrap_or_default();
    // schemars 0.8 用 title/definitions；id 通过 const 字段表达。
    assert!(
        schema.to_string().contains("atlas.behavior_contract/1"),
        "schema 必须包含 canonical kind: {schema}"
    );
    let _ = id;
}
