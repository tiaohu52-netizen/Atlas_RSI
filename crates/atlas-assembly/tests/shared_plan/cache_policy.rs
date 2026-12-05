//! 缓存策略面：同源去重、条目上限淘汰、字节预算与旧 schema 替换。

use super::*;
use atlas_assembly::shared_plan::SemanticIdentity;
use atlas_assembly::{run_shared_plan, run_shared_plan_with_cache_budget, run_shared_plan_with_options, Catalog};

#[test]
fn shared_plan_deduplicates_identical_uncached_nodes() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let mut plan = fixture(2.0, &["sum"]);
    plan.nodes[0].semantic_key.clear();
    let sum_inputs = plan.nodes[0].inputs.clone();
    plan.nodes.push(node("sum2", "arithmetic.add", sum_inputs, "", "read"));
    plan.roots.push("sum2".into());
    let run = run_shared_plan(&catalog, None, &plan, &plan.roots, None).unwrap();
    assert!(run.complete, "{:?}", run.steps);
    assert_eq!(run.evaluations, 1);
    assert_eq!(run.cache_hits, 1);
    assert_eq!(run.steps["sum2"].status, "cached");
    assert_eq!(run.steps["sum2"].output.as_ref().unwrap().value, json!(5.0));
    assert!(run.steps["sum2"].provenance.is_some());
}

#[test]
fn cache_max_entries_prunes_least_recently_used() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let cache = cache_path();
    let plan = fixture(2.0, &["scaled1", "scaled2"]);
    let first = run_shared_plan_with_options(
        &catalog, None, &plan, &plan.roots, Some(&cache), Some(1),
    )
    .unwrap();
    assert_eq!(first.evaluations, 3);
    let saved: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&cache).unwrap()).unwrap();
    assert_eq!(saved["entries"].as_object().unwrap().len(), 1);

    let second = run_shared_plan_with_options(
        &catalog, None, &plan, &plan.roots, Some(&cache), Some(1),
    )
    .unwrap();
    assert_eq!(second.evaluations, 2);
    let saved: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&cache).unwrap()).unwrap();
    assert_eq!(saved["entries"].as_object().unwrap().len(), 1);
    let _ = std::fs::remove_file(cache);
}

#[test]
fn cache_byte_budget_counts_semantic_fields_and_never_exceeds() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let mut plan = fixture(2.0, &["scaled1", "scaled2"]);
    let mut scope = BTreeMap::new();
    for index in 0..200 {
        scope.insert(format!("k{index:03}"), format!("v{index:03}"));
    }
    plan.nodes[0].semantic = Some(SemanticIdentity {
        model_identity: "model:abc".into(),
        unit: "percent".into(),
        estimator: "mean".into(),
        scope,
        condition: BTreeMap::new(),
    });

    let entry_bytes = |entry: &serde_json::Value| -> usize {
        ["value", "provenance", "semantic"]
            .iter()
            .filter_map(|key| entry.get(*key))
            .map(|value| serde_json::to_vec(value).unwrap().len())
            .sum()
    };

    let probe = cache_path();
    run_shared_plan_with_cache_budget(&catalog, None, &plan, &plan.roots, Some(&probe), None, None)
        .unwrap();
    let saved: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&probe).unwrap()).unwrap();
    let entries = saved["entries"].as_object().unwrap();
    assert_eq!(entries.len(), 3);
    let mut sizes: Vec<usize> = entries.values().map(entry_bytes).collect();
    sizes.sort();
    let budget = sizes[0] + sizes[1];
    let _ = std::fs::remove_file(probe);

    let cache = cache_path();
    let run = run_shared_plan_with_cache_budget(
        &catalog,
        None,
        &plan,
        &plan.roots,
        Some(&cache),
        None,
        Some(budget),
    )
    .unwrap();
    assert!(run.complete, "{:?}", run.steps);
    let saved: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&cache).unwrap()).unwrap();
    let entries = saved["entries"].as_object().unwrap();
    assert!(!entries.is_empty(), "one small entry must still fit");
    assert!(
        entries.len() <= 2,
        "the semantic-heavy entry must be evicted before the budget is exceeded"
    );
    let total: usize = entries.values().map(entry_bytes).sum();
    assert!(total <= budget, "cache holds {total} bytes over budget {budget}");
    let _ = std::fs::remove_file(cache);

    let tiny = cache_path();
    let run = run_shared_plan_with_cache_budget(
        &catalog,
        None,
        &plan,
        &plan.roots,
        Some(&tiny),
        None,
        Some(1),
    )
    .unwrap();
    assert!(run.complete);
    let saved: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&tiny).unwrap()).unwrap();
    assert!(saved["entries"].as_object().unwrap().is_empty());
    let _ = std::fs::remove_file(tiny);
}

#[test]
fn old_cache_schema_is_ignored_and_replaced() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let cache = cache_path();
    std::fs::write(&cache, br#"{"schema":"atlas.shared_plan_cache/1","entries":{}}"#).unwrap();
    let plan = fixture(2.0, &["sum"]);
    let run = run_shared_plan(&catalog, None, &plan, &plan.roots, Some(&cache)).unwrap();
    assert_eq!(run.evaluations, 1);
    let saved: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&cache).unwrap()).unwrap();
    assert_eq!(saved["schema"], "atlas.shared_plan_cache/2");
    let _ = std::fs::remove_file(cache);
}

