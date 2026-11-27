use super::*;

#[test]
fn request_defaults_are_explicit_about_shipped() {
    let item = NormalizeRequest::new(vec!["formula f(x: u[]) -> u = mean(x)".to_string()]);
    let text = serde_json::to_string(&item).unwrap();
    // shipped=true 不落盘也要能读回来（默认开）；空数组字段省略。
    assert!(text.contains("\"shipped\":true") || !text.contains("shipped"), "{text}");
    let back: NormalizeRequest = serde_json::from_str(&text).unwrap();
    assert_eq!(back, item);
}

#[test]
fn normalized_document_round_trips() {
    let document = NormalizedDefinitions::new(vec![NormalizedDefinition {
        name: "f".to_string(),
        kind: "formula".to_string(),
        digest: "sha256:aa".to_string(),
        canonical: "kind=formula".to_string(),
        ops: vec!["demo.f".to_string()],
        dependencies: Vec::new(),
    }]);
    let text = serde_json::to_string(&document).unwrap();
    let back: NormalizedDefinitions = serde_json::from_str(&text).unwrap();
    assert_eq!(back, document);
    assert_eq!(back.get("f").unwrap().digest, "sha256:aa");
    assert!(back.get("nope").is_none());
}

#[test]
fn schema_ids_are_registered() {
    for (kind, id) in [
        ("normalize_request", SCHEMA_NORMALIZE_REQUEST),
        ("normalized_definition", SCHEMA_NORMALIZED_DEFINITION),
    ] {
        assert!(crate::try_schema_of(kind).is_ok(), "{kind} 必须能导出 schema");
        assert_eq!(crate::kind_of_schema(id), Some(kind));
        assert!(crate::SCHEMA_IDS.contains(&(kind, id)));
    }
}
