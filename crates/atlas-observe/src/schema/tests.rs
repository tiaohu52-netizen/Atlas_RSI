use super::*;

#[test]
fn every_kind_has_a_schema_and_an_id() {
    assert_eq!(SCHEMA_KINDS.len(), SCHEMA_IDS.len());
    for kind in SCHEMA_KINDS {
        let schema = schema_of(kind).unwrap_or_else(|| panic!("kind `{kind}` 没有 schema"));
        assert!(
            schema.get("properties").is_some(),
            "kind `{kind}` 的 schema 应是 object"
        );
        let (_, id) = SCHEMA_IDS
            .iter()
            .find(|(mapped, _)| *mapped == kind)
            .unwrap_or_else(|| panic!("kind `{kind}` 不在 SCHEMA_IDS 里"));
        assert_eq!(kind_of_schema(id), Some(kind));
        assert_eq!(schema_of(kind).unwrap(), schema);
    }
}

#[test]
fn kind_and_schema_id_are_one_to_one() {
    let mut kinds = std::collections::BTreeSet::new();
    let mut ids = std::collections::BTreeSet::new();
    for (kind, id) in SCHEMA_IDS {
        assert!(kinds.insert(kind), "kind `{kind}` 重复");
        assert!(ids.insert(id), "schema id `{id}` 重复");
        assert_eq!(kind_of_schema(id), Some(kind));
    }
    assert_eq!(SCHEMA_KINDS.len(), kinds.len());
}

#[test]
fn unknown_kind_and_unknown_schema_are_none() {
    assert!(schema_of("observation_plans").is_none());
    assert!(schema_of("").is_none());
    assert_eq!(kind_of_schema("atlas.observation_graph/2"), None);
    assert_eq!(kind_of_schema("atlas.observation/0"), None);
}

#[test]
fn schemas_are_open_vocabulary_and_carry_the_schema_id() {
    let plan = schema_of("observation_graph").unwrap();
    let text = plan.to_string();
    assert!(text.contains(SCHEMA_OBSERVATION_GRAPH));
    assert!(text.contains("\"nodes\""));
    assert!(text.contains("\"outputs\""));
    assert!(!text.contains("\"sample_count\""), "计划里没有 sample_count");
    // 开放词表在 schema 层是裸 string，不枚举取值（词表开放）。
    for name in ["CapturePolicy", "ObservationMode", "ObservationPhase", "PortKind"] {
        let definition = &plan["definitions"][name];
        assert_eq!(
            definition["type"], "string",
            "开放词表 `{name}` 的 schema 应是裸 string：{definition}"
        );
        assert!(
            definition.get("enum").is_none(),
            "开放词表 `{name}` 不应被封闭成 enum"
        );
    }
    let observation = schema_of("observation").unwrap().to_string();
    assert!(observation.contains(SCHEMA_OBSERVATION));
    assert!(observation.contains("\"events\""));
    assert!(observation.contains("\"sample_count\""));
    assert!(observation.contains("\"state_version\""));
}
