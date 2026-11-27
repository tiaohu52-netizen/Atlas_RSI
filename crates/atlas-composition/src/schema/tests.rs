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

#[test]
fn file_names_are_namespaced() {
    for (kind, _) in SCHEMA_IDS.iter() {
        let name = file_name(kind);
        assert!(name.starts_with("atlas."), "{name} must be atlas-namespaced");
        assert!(name.ends_with(".schema.json"), "{name} must be a schema file");
    }
}
