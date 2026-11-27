use super::*;

#[test]
fn every_kind_resolves_and_is_open_vocabulary() {
    for kind in SCHEMA_KINDS {
        let schema = schema_of(kind).unwrap();
        assert!(!schema["title"].as_str().unwrap_or("").is_empty());
    }
    let computation = schema_of("computation").unwrap().to_string();
    assert!(computation.contains("atlas.computation/2"));
    assert!(computation.contains("\"role\""));
    assert!(computation.contains("\"op\""));
    let result = schema_of("computation_result").unwrap().to_string();
    assert!(result.contains("atlas.computation_result/2"));
    assert!(result.contains("needs_backend"));
    let query = schema_of("query").unwrap().to_string();
    assert!(query.contains("atlas.query/1"));
    assert!(query.contains("\"max_assignments\""));
    let query_result = schema_of("query_result").unwrap().to_string();
    assert!(query_result.contains("atlas.query_result/1"));
    assert!(query_result.contains("\"unobserved\""));
    for kind in ["model", "corpus", "variable", "task", "condition"] {
        let schema = schema_of(kind).unwrap().to_string();
        assert!(schema.contains("\"identity\""), "{kind} 缺 facet 表");
        assert!(schema.contains("\"visibility\""), "{kind} 缺可见度");
    }
    assert!(schema_of("unknown").is_none());
    let nla = schema_of("nla_stability_certificate").unwrap().to_string();
    assert!(nla.contains("atlas.nla_stability_certificate/1"));
    assert!(nla.contains("eta_bound"));
    assert!(nla.contains("forward_bound"));
    assert!(nla.contains("conditions"));
    let table = schema_of("nla_method_table").unwrap().to_string();
    assert!(table.contains("atlas.nla_method_table/1"));
    assert!(table.contains("citation"));
}

#[test]
fn computation_shard_schema_is_registered() {
    assert!(SCHEMA_KINDS.contains(&"computation_shard"));
    assert!(SCHEMA_IDS
        .iter()
        .any(|(kind, id)| *kind == "computation_shard" && *id == SCHEMA_COMPUTATION_SHARD));
    let shard = schema_of("computation_shard").unwrap().to_string();
    assert!(shard.contains("atlas.computation_shard/1"));
    assert!(shard.contains("resolved_inputs"));
    assert!(shard.contains("\"shard\""));
}
