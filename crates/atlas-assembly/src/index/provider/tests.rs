use super::*;

#[test]
fn component_index_preserves_declared_and_derived_levels() {
    let catalog = Catalog::discover();
    let index = ComponentIndex::from_catalog(&catalog, None);
    let process = index.components.iter().find(|record| record.id == "process").unwrap();
    assert!(!process.source_levels.declared.is_empty());
    assert!(!process.source_levels.derived.is_empty());
    assert!(process.source_levels.observed.is_empty());
    assert_eq!(process.implementation_language, "rust");
    assert!(process.ports.keys().any(|id| id == "process.validate"));
}

/// Reject schema, port, and evidence-level drift.
#[test]
fn index_rejects_schema_port_and_evidence_drift() {
    let catalog = Catalog::discover();
    let mut index = ComponentIndex::from_catalog(&catalog, None);
    index.schema = "atlas.component_index/999".into();
    let record = index.components.iter_mut().find(|record| record.id == "process").unwrap();
    record.ports.get_mut("process.validate").unwrap()[0].schema.push_str("/drift");
    record.source_levels.observed.push("component:process".into());
    let errors = index.check(&catalog);
    assert!(errors.iter().any(|error| error.starts_with("schema_mismatch")));
    assert!(errors.iter().any(|error| error.starts_with("port_drift")));
    assert!(errors.iter().any(|error| error.starts_with("evidence_drift")));
}

#[test]
fn records_are_sorted_and_do_not_claim_observations() {
    let catalog = Catalog::discover();
    let index = ComponentIndex::from_catalog(&catalog, None);
    let ids = index.components.iter().map(|record| record.id.as_str()).collect::<Vec<_>>();
    assert!(ids.windows(2).all(|window| window[0] <= window[1]));
    assert!(index.components.iter().all(|record| record.source_levels.observed.is_empty()));
}
