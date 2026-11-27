use super::*;

#[test]
fn every_kind_has_a_schema_and_round_trips_its_id() {
    assert_eq!(SCHEMA_KINDS.len(), SCHEMA_IDS.len());
    for kind in SCHEMA_KINDS {
        assert!(schema_of(kind).is_some(), "{kind} 必须能生成 schema");
        let id = SCHEMA_IDS.iter().find(|(k, _)| *k == kind).map(|(_, i)| *i).unwrap();
        assert_eq!(kind_of_schema(id), Some(kind), "{id} 必须能反查回 {kind}");
    }
    assert!(kind_of_schema("atlas.not_a_kind/1").is_none());
    assert_eq!(kind_of_schema(SCHEMA_WEIGHT_PRUNING_REQUEST), Some("weight_pruning_request"));
    assert_eq!(kind_of_schema(SCHEMA_WEIGHT_PRUNING), Some("weight_pruning"));
    assert_eq!(kind_of_schema(SCHEMA_WEIGHT_BUDGET_REQUEST), Some("weight_budget_request"));
    assert_eq!(kind_of_schema(SCHEMA_WEIGHT_BUDGET), Some("weight_budget"));
}
