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
fn level_names_are_open_strings_in_the_schema() {
    let schema = schema_of("access_level_contract").expect("access_level_contract schema");
    let text = schema.to_string();
    // 层级名必须是开放 string，不是闭合 enum。
    assert!(
        !text.contains("\"L0\"") || !text.contains("\"enum\""),
        "层级名不得被硬编码成闭合枚举: {text}"
    );
    assert!(text.contains("atlas.access_level_contract/1"));
}
