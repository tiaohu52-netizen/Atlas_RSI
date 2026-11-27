use super::*;

#[test]
fn every_kind_has_schema() {
    for kind in SCHEMA_KINDS {
        assert!(schema_of(kind).is_some(), "{kind} has no schema");
    }
}

#[test]
fn kind_of_schema_round_trips() {
    for (kind, id) in SCHEMA_IDS.iter() {
        assert_eq!(kind_of_schema(id), Some(*kind), "{id} -> {kind}");
    }
}
