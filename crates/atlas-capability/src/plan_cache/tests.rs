use super::*;
use crate::plan::OperationPort;

fn operation(id: &str, output: &str) -> OperationSpec {
    OperationSpec {
        id: id.into(),
        component: "test".into(),
        inputs: vec![OperationPort {
            role: "x".into(),
            schema: "l1.a".into(),
            required: true,
            value: None,
        }],
        constraints: Vec::new(),
        output_schema: output.into(),
        read_only: true,
        deterministic: true,
    }
}

fn operations() -> Vec<OperationSpec> {
    let mut blocked = operation("blocked", "q1");
    blocked.read_only = false;
    vec![operation("q1", "q1"), operation("q2", "q2"), blocked]
}

#[test]
fn catalog_digest_changes_with_any_field() {
    let base = operations();
    let digest = catalog_digest(&base);
    let mut changed = base.clone();
    changed[0].id = "q1b".into();
    assert_ne!(digest, catalog_digest(&changed));
    let mut changed = base.clone();
    changed[0].inputs[0].schema = "l1.b".into();
    assert_ne!(digest, catalog_digest(&changed));
    let mut changed = base;
    changed[0].output_schema = "q1b".into();
    assert_ne!(digest, catalog_digest(&changed));
}

#[test]
fn cache_hits_and_digest_change_invalidates() {
    let operations = operations();
    let digest = catalog_digest(&operations);
    let mut cache = PlanCache::new(&digest, 8, 0);
    let plan = cache.plan(&operations, "q2", &["l1.a".into()], &[]);
    assert!(plan.complete);
    assert_eq!(cache.hits, 0);
    let again = cache.plan(&operations, "q2", &["l1.a".into()], &[]);
    assert_eq!(plan, again);
    assert_eq!(cache.hits, 1);
    let reloaded = PlanCache::load(None, "sha256:other", 8, 0);
    assert!(reloaded.is_empty());
}

#[test]
fn lru_enforces_entry_budget() {
    let operations = operations();
    let digest = catalog_digest(&operations);
    let mut cache = PlanCache::new(&digest, 2, 0);
    for target in ["q1", "q2"] {
        cache.plan(&operations, target, &["l1.a".into()], &[]);
    }
    cache.plan(&operations, "q2", &["l1.a".into()], &[]);
    cache.plan(&operations, "q1", &["l1.a".into()], &[]);
    // The first target was refreshed, so the new insert evicts the oldest.
    cache.insert(
        &PlanCacheKey::new(&digest, "q3", &["l1.a".into()], &[]),
        plan_with_preferences(&operations, &["l1.a"], "q3", &[]),
    );
    assert!(cache.len() <= 2);
}

#[test]
fn byte_budget_is_enforced_and_oversized_entry_is_refused() {
    let operations = operations();
    let digest = catalog_digest(&operations);
    let mut cache = PlanCache::new(&digest, 8, 1);
    cache.plan(&operations, "q2", &["l1.a".into()], &[]);
    assert!(cache.is_empty(), "a single entry above the budget cannot be cached");
    assert!(cache.estimated_bytes() <= 1);
}

#[test]
fn failed_plan_is_cached_with_its_diagnostics() {
    let operations = operations();
    let digest = catalog_digest(&operations);
    let mut cache = PlanCache::new(&digest, 8, 0);
    let plan = cache.plan(&operations, "unknown", &["l1.a".into()], &[]);
    assert!(!plan.complete);
    let again = cache.plan(&operations, "unknown", &["l1.a".into()], &[]);
    assert_eq!(plan, again);
    assert_eq!(cache.hits, 1);
}

#[test]
fn index_is_a_projection_of_admitted_operations() {
    let operations = operations();
    let digest = catalog_digest(&operations);
    let index = PlanIndex::from_operations(&digest, &operations);
    assert_eq!(index.operations, 2);
    assert_eq!(index.lookup("q1"), ["q1".to_string()]);
    assert!(index.lookup("q3").is_empty());
    assert!(index.matches(&operations));
    let mut changed = operations;
    changed.push(operation("q3", "q3"));
    assert!(!index.matches(&changed));
    assert_eq!(PlanIndex::load(Path::new("/nonexistent"), &digest), None);
}

#[test]
fn snapshots_round_trip_and_verify() {
    let operations = operations();
    let digest = catalog_digest(&operations);
    let path = std::env::temp_dir().join(format!("atlas-plan-cache-{digest}.json"));
    let mut cache = PlanCache::new(&digest, 8, 0);
    cache.plan(&operations, "q2", &["l1.a".into()], &[]);
    cache.save(&path).expect("cache saves");
    let loaded = PlanCache::load(Some(&path), &digest, 8, 0);
    assert_eq!(loaded.len(), 1);
    assert!(loaded.verify().is_empty());
    let _ = fs::remove_file(&path);
}
