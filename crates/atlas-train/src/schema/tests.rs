use super::*;

#[test]
fn every_train_kind_has_one_schema_id_and_reverse_lookup() {
    let declared = SCHEMA_KINDS.iter().copied().collect::<std::collections::BTreeSet<_>>();
    let mapped = SCHEMA_IDS.iter().map(|(kind, _)| *kind).collect::<std::collections::BTreeSet<_>>();
    assert_eq!(declared, mapped);
    for (kind, id) in SCHEMA_IDS {
        assert_eq!(kind_of_schema(id), Some(kind));
        assert!(schema_of(kind).is_some());
    }
    assert_eq!(kind_of_schema("atlas.not_train/1"), None);
    assert!(schema_of("not_train").is_none());
}
