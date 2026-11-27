use super::*;

#[test]
fn every_kind_has_a_schema_and_an_id() {
    assert_eq!(SCHEMA_KINDS.len(), SCHEMA_IDS.len());
    for kind in SCHEMA_KINDS {
        assert!(schema_of(kind).is_some(), "kind `{kind}` 没有 schema");
        let (_, id) = SCHEMA_IDS
            .iter()
            .find(|(mapped, _)| *mapped == kind)
            .expect("kind 不在 SCHEMA_IDS");
        assert_eq!(kind_of_schema(id), Some(kind));
        assert!(file_name(kind).starts_with("atlas."));
    }
}
