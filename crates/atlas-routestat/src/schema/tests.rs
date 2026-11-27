use super::*;

#[test]
fn schema_ids_are_self_consistent() {
    for kind in SCHEMA_KINDS {
        let id = SCHEMA_IDS.iter().find(|(k, _)| *k == kind).unwrap().1;
        assert_eq!(kind_of_schema(id), Some(kind));
        assert!(schema_of(kind).is_some());
        assert!(file_name(kind).starts_with("atlas.routestat_"));
    }
    assert_eq!(kind_of_schema("atlas.routestat_snapshot/2"), None);
}
