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
        assert_eq!(kind_of_schema(schema_id), Some(kind));
    }
}

#[test]
fn observation_plan_does_not_reuse_the_flow_plan_schema() {
    assert_eq!(SCHEMA_OBSERVATION_PLAN, "atlas.observation_plan/1");
    assert_ne!(SCHEMA_OBSERVATION_PLAN, "atlas.plan/1");
    assert_eq!(kind_of_schema("atlas.plan/1"), None);
}
