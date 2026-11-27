//! 递归 schema 导出的自检。

use super::*;

#[test]
fn every_kind_has_a_schema_and_round_trips_through_schema_id() {
    assert_eq!(SCHEMA_KINDS.len(), SCHEMA_IDS.len());
    for kind in SCHEMA_KINDS {
        assert!(schema_of(kind).is_some(), "{kind} 必须能生成 schema");
        let id = SCHEMA_IDS
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, id)| *id)
            .unwrap();
        assert_eq!(kind_of_schema(id), Some(kind), "{id} 必须能反查回 {kind}");
    }
    assert!(schema_of("unknown").is_none());
    assert!(kind_of_schema("atlas.unknown/9").is_none());
}
