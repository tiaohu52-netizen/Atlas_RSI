use super::*;

#[test]
fn every_kind_has_a_schema_and_a_schema_id() {
    assert_eq!(SCHEMA_KINDS.len(), SCHEMA_IDS.len());
    for kind in SCHEMA_KINDS {
        assert!(
            schema_of(kind).is_some(),
            "kind `{kind}` 没有对应的 Rust schema"
        );
        let (_, schema_id) = SCHEMA_IDS
            .iter()
            .find(|(mapped, _)| *mapped == kind)
            .unwrap_or_else(|| panic!("kind `{kind}` 不在 SCHEMA_IDS 里"));
        assert_eq!(
            kind_of_schema(schema_id),
            Some(kind),
            "schema `{schema_id}` 反查不回 kind `{kind}`"
        );
    }
}

#[test]
fn unknown_schema_id_is_not_mapped() {
    assert_eq!(kind_of_schema("atlas.nope/1"), None);
}
