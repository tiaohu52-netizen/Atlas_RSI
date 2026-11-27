use super::*;

#[test]
fn every_kind_has_a_schema_and_an_id() {
    assert_eq!(SCHEMA_KINDS.len(), SCHEMA_IDS.len());
    for kind in SCHEMA_KINDS {
        let schema = schema_of(kind).expect("kind 没有 schema");
        assert_eq!(
            schema.get("$schema").and_then(|value| value.as_str()),
            Some("http://json-schema.org/draft-07/schema#")
        );
        let (_, id) = SCHEMA_IDS
            .iter()
            .find(|(mapped, _)| *mapped == kind)
            .expect("kind 不在 SCHEMA_IDS");
        assert_eq!(kind_of_schema(id), Some(kind));
    }
}

#[test]
fn open_vocabularies_are_strings_not_enums() {
    let schema = schema_of("backend_result").unwrap();
    let text = schema.to_string();
    assert!(text.contains("\"status\""));
    assert!(text.contains("\"string\""));
    assert!(!text.contains("\"needs_backend\""));
}
