use atlas_assembly::shared_plan::{SemanticIdentity, SharedDerivation};
use atlas_assembly::{
    merge_shared_plans, operation, operation_result_ready, run_shared_plan,
    run_shared_plan_with_cache_budget, run_shared_plan_with_options, Catalog, Component,
    ComponentAdapter, Operation, OperationResult, SharedNode, SharedPlan, TypedValue,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;

struct Arithmetic;
impl ComponentAdapter for Arithmetic {
    fn component(&self) -> Component {
        Component {
            id: "arithmetic".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "arithmetic",
                    "add",
                    &[
                        ("a", "atlas.value.scalar/1", "left"),
                        ("b", "atlas.value.scalar/1", "right"),
                    ],
                    ("sum", "atlas.value.scalar/1", "sum"),
                    true,
                    None,
                ),
                operation(
                    "arithmetic",
                    "scale",
                    &[
                        ("value", "atlas.value.scalar/1", "input"),
                        ("factor", "atlas.value.scalar/1", "factor"),
                    ],
                    ("product", "atlas.value.scalar/1", "product"),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![],
        }
    }
    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let value = match operation.id.as_str() {
            "arithmetic.add" => inputs["a"].value.as_f64().unwrap() + inputs["b"].value.as_f64().unwrap(),
            "arithmetic.scale" => inputs["value"].value.as_f64().unwrap() * inputs["factor"].value.as_f64().unwrap(),
            _ => f64::NAN,
        };
        if value.is_finite() {
            operation_result_ready(operation, json!(value), inputs)
        } else {
            atlas_assembly::failure(operation, atlas_assembly::ResultStatus::Error, "math", "value", "non-finite", "fix inputs")
        }
    }
}

struct Nondeterministic;
impl ComponentAdapter for Nondeterministic {
    fn component(&self) -> Component {
        let mut tick = operation(
            "nondet",
            "tick",
            &[],
            ("value", "atlas.value.scalar/1", "value"),
            true,
            None,
        );
        tick.deterministic = false;
        Component {
            id: "nondet".into(),
            version: "1".into(),
            operations: vec![tick],
            non_authorities: vec![],
        }
    }
    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        operation_result_ready(operation, json!(1.0), inputs)
    }
}

fn scalar(value: f64) -> TypedValue {
    TypedValue { schema: "atlas.value.scalar/1".into(), value: json!(value) }
}

fn node(id: &str, operation: &str, inputs: BTreeMap<String, String>, key: &str, effect: &str) -> SharedNode {
    SharedNode {
        id: id.into(),
        operation: operation.into(),
        kind: atlas_assembly::shared_plan::NODE_KIND_CATALOG.into(),
        effect: effect.into(),
        inputs,
        semantic_key: key.into(),
        semantic: None,
        output_schema: "atlas.value.scalar/1".into(),
    }
}

fn fixture(a: f64, roots: &[&str]) -> SharedPlan {
    let mut sum = BTreeMap::new();
    sum.insert("a".into(), "global:a".into());
    sum.insert("b".into(), "global:b".into());
    let mut s1 = BTreeMap::new();
    s1.insert("value".into(), "cell:sum".into());
    s1.insert("factor".into(), "global:f1".into());
    let mut s2 = BTreeMap::new();
    s2.insert("value".into(), "cell:sum".into());
    s2.insert("factor".into(), "global:f2".into());
    let mut globals = BTreeMap::new();
    globals.insert("a".into(), scalar(a));
    globals.insert("b".into(), scalar(3.0));
    globals.insert("f1".into(), scalar(4.0));
    globals.insert("f2".into(), scalar(5.0));
    SharedPlan {
        schema: atlas_assembly::shared_plan::SCHEMA_SHARED_PLAN.into(),
        id: "shared-arithmetic".into(),
        globals,
        nodes: vec![
            node("sum", "arithmetic.add", sum, "arithmetic.add|v1", "read"),
            node("scaled1", "arithmetic.scale", s1, "arithmetic.scale|v1|f1", "read"),
            node("scaled2", "arithmetic.scale", s2, "arithmetic.scale|v1|f2", "read"),
        ],
        derivations: Vec::new(),
        roots: roots.iter().map(|s| s.to_string()).collect(),
    }
}

fn cache_path() -> PathBuf {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    std::env::temp_dir().join(format!("atlas-shared-plan-{}-{nanos}.json", std::process::id()))
}

fn sum_only(a: f64) -> SharedPlan {
    let mut plan = fixture(a, &["sum"]);
    plan.id = "sum-plan".into();
    plan.nodes.truncate(1);
    plan.globals.remove("f1");
    plan.globals.remove("f2");
    plan
}

fn scaled(a: f64) -> SharedPlan {
    let mut plan = fixture(a, &["scaled1"]);
    plan.id = "scaled-plan".into();
    plan
}

#[test]
fn plan_and_result_have_distinct_schema_ids() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let plan = fixture(2.0, &["sum"]);
    let result = run_shared_plan(&catalog, None, &plan, &plan.roots, None).unwrap();
    assert_eq!(plan.schema, atlas_assembly::shared_plan::SCHEMA_SHARED_PLAN);
    assert_eq!(
        result.schema,
        atlas_assembly::shared_plan::SCHEMA_SHARED_PLAN_RESULT
    );
    assert_ne!(plan.schema, result.schema);
    assert_eq!(
        result.code_version.as_deref(),
        option_env!("ATLAS_CODE_VERSION")
    );
}

#[test]
fn shared_plan_reuses_cells_and_persists_cache() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let cache = cache_path();
    let plan = fixture(2.0, &["scaled1", "scaled2"]);
    let first = run_shared_plan(&catalog, None, &plan, &plan.roots, Some(&cache)).unwrap();
    assert!(first.complete, "{:?}", first.steps);
    assert_eq!(first.evaluations, 3);
    assert_eq!(first.cache_hits, 0);
    assert_eq!(first.steps["sum"].output.as_ref().unwrap().value, json!(5.0));
    assert_eq!(first.steps["sum"].operation, "arithmetic.add");
    let provenance = first.steps["sum"]
        .provenance
        .as_ref()
        .expect("fresh ready step keeps operation provenance");
    assert_eq!(provenance["component"], json!("arithmetic"));
    assert_eq!(provenance["operation_version"], json!("1"));
    assert_eq!(first.steps["scaled1"].output.as_ref().unwrap().value, json!(20.0));
    let second = run_shared_plan(&catalog, None, &plan, &plan.roots, Some(&cache)).unwrap();
    assert_eq!(second.evaluations, 0);
    assert_eq!(second.cache_hits, 3);
    assert_eq!(second.steps["sum"].operation, "arithmetic.add");
    assert_eq!(
        second.steps["sum"].provenance,
        first.steps["sum"].provenance
    );
    let selected = run_shared_plan(&catalog, None, &plan, &["scaled1".into()], Some(&cache)).unwrap();
    assert_eq!(selected.evaluations, 0);
    assert!(selected.steps.get("scaled2").is_none());
    let changed = fixture(10.0, &["scaled1", "scaled2"]);
    let third = run_shared_plan(&catalog, None, &changed, &changed.roots, Some(&cache)).unwrap();
    assert_eq!(third.evaluations, 3);
    let _ = std::fs::remove_file(cache);
}

#[test]
fn shared_plan_rejects_actions_and_unknown_operations() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let mut plan = fixture(2.0, &["scaled1"]);
    plan.nodes[0].effect = "action".into();
    let action = run_shared_plan(&catalog, None, &plan, &plan.roots, None).unwrap();
    assert!(!action.complete);
    assert_eq!(action.steps["sum"].status, "action_rejected");
    let mut unknown = fixture(2.0, &["sum"]);
    unknown.nodes[0].operation = "missing.operation".into();
    let missing = run_shared_plan(&catalog, None, &unknown, &unknown.roots, None).unwrap();
    assert!(!missing.complete);
    assert_eq!(missing.steps["sum"].status, "unknown_operation");
}

#[test]
fn merged_plans_share_common_cells_once() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let sum_only = sum_only(2.0);
    let scaled = scaled(2.0);
    let mut duplicate = scaled.clone();
    duplicate.id = "scaled-plan-copy".into();
    let merged = merge_shared_plans(&[sum_only, scaled, duplicate]).unwrap();
    assert!(merged.id.starts_with("merge:"));
    assert_eq!(merged.nodes.len(), 2);
    assert_eq!(merged.roots.len(), 2);
    assert!(merged.roots.contains(&"n1".to_string()));
    assert!(merged.roots.contains(&"n2".to_string()));
    let run = run_shared_plan(&catalog, None, &merged, &merged.roots, None).unwrap();
    assert!(run.complete, "{:?}", run.steps);
    assert_eq!(run.evaluations, 2);
    assert_eq!(run.steps["n1"].output.as_ref().unwrap().value, json!(5.0));
    assert_eq!(run.steps["n2"].output.as_ref().unwrap().value, json!(20.0));
}

#[test]
fn merge_is_independent_of_plan_order() {
    let sum = sum_only(2.0);
    let scaled = scaled(2.0);
    let forward = merge_shared_plans(&[sum.clone(), scaled.clone()]).unwrap();
    let reverse = merge_shared_plans(&[scaled, sum]).unwrap();
    assert_eq!(forward, reverse);
}

#[test]
fn merge_rejects_same_id_with_different_content() {
    let error = merge_shared_plans(&[sum_only(2.0), sum_only(10.0)]).unwrap_err();
    assert!(error.contains("share plan id"), "{error}");
}

#[test]
fn merging_the_same_plan_twice_is_idempotent() {
    let plan = sum_only(2.0);
    let merged = merge_shared_plans(&[plan.clone(), plan]).unwrap();
    assert_eq!(merged.nodes.len(), 1);
    assert_eq!(merged.roots.len(), 1);
}

#[test]
fn merge_rejects_conflicting_globals() {
    let left = sum_only(2.0);
    let mut right = sum_only(10.0);
    right.id = "sum-plan-10".into();
    let error = merge_shared_plans(&[left, right]).unwrap_err();
    assert!(error.contains("conflicting"), "{error}");
}

#[test]
fn merge_rejects_out_of_order_cell_references() {
    let mut plan = fixture(2.0, &["sum"]);
    plan.nodes[0].inputs.insert("a".into(), "cell:later".into());
    let error = merge_shared_plans(&[plan]).unwrap_err();
    assert!(error.contains("before it is defined"), "{error}");
}

#[test]
fn shared_plan_rejects_nondeterministic_operations() {
    let mut catalog = Catalog::new();
    catalog.register(Nondeterministic);
    let plan = SharedPlan {
        schema: atlas_assembly::shared_plan::SCHEMA_SHARED_PLAN.into(),
        id: "nondet".into(),
        globals: BTreeMap::new(),
        nodes: vec![node("n1", "nondet.tick", BTreeMap::new(), "nondet.tick|v1", "read")],
        derivations: Vec::new(),
        roots: vec!["n1".into()],
    };
    let run = run_shared_plan(&catalog, None, &plan, &plan.roots, None).unwrap();
    assert!(!run.complete);
    assert_eq!(run.evaluations, 0);
    assert_eq!(run.steps["n1"].status, "nondeterministic_rejected");
}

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

fn identity(estimator: &str, unit: &str, split: &str, seed: &str) -> SemanticIdentity {
    SemanticIdentity {
        model_identity: "model:abc".into(),
        unit: unit.into(),
        estimator: estimator.into(),
        scope: BTreeMap::from([("split".to_string(), split.to_string())]),
        condition: BTreeMap::from([("seed".to_string(), seed.to_string())]),
    }
}

fn read_single_cache_key(path: &std::path::Path) -> String {
    let saved: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let entries = saved["entries"].as_object().unwrap();
    assert_eq!(entries.len(), 1, "expected one cached artifact: {saved}");
    entries.keys().next().unwrap().clone()
}

/// Produce and cache one artifact with a declared semantic identity.
fn cached_source() -> (Catalog, PathBuf, String) {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let cache = cache_path();
    let mut globals = BTreeMap::new();
    globals.insert("a".into(), scalar(2.0));
    globals.insert("b".into(), scalar(3.0));
    let plan = SharedPlan {
        schema: atlas_assembly::shared_plan::SCHEMA_SHARED_PLAN.into(),
        id: "source".into(),
        globals,
        nodes: vec![SharedNode {
            id: "sum".into(),
            operation: "arithmetic.add".into(),
            kind: atlas_assembly::shared_plan::NODE_KIND_CATALOG.into(),
            effect: "read".into(),
            inputs: BTreeMap::from([
                ("a".into(), "global:a".into()),
                ("b".into(), "global:b".into()),
            ]),
            semantic_key: "artifact|mean".into(),
            semantic: Some(identity("mean", "nats", "test", "1")),
            output_schema: "atlas.value.scalar/1".into(),
        }],
        derivations: Vec::new(),
        roots: vec!["sum".into()],
    };
    let first = run_shared_plan(&catalog, None, &plan, &plan.roots, Some(&cache)).unwrap();
    assert_eq!(first.steps["sum"].hit_kind.as_deref(), Some("computed"));
    assert_eq!(first.steps["sum"].output.as_ref().unwrap().value, json!(5.0));
    let key = read_single_cache_key(&cache);
    (catalog, cache, key)
}

fn derivation_plan(operation: &str, effect: &str) -> SharedPlan {
    SharedPlan {
        schema: atlas_assembly::shared_plan::SCHEMA_SHARED_PLAN.into(),
        id: "derive-scale".into(),
        globals: BTreeMap::from([
            ("source".into(), scalar(5.0)),
            ("factor".into(), scalar(2.0)),
        ]),
        nodes: vec![SharedNode {
            id: "derive".into(),
            operation: operation.into(),
            kind: atlas_assembly::shared_plan::NODE_KIND_CATALOG.into(),
            effect: effect.into(),
            inputs: BTreeMap::from([
                ("value".into(), "global:source".into()),
                ("factor".into(), "global:factor".into()),
            ]),
            semantic_key: "derive|scale".into(),
            semantic: None,
            output_schema: "atlas.value.scalar/1".into(),
        }],
        derivations: Vec::new(),
        roots: vec!["derive".into()],
    }
}

#[allow(clippy::too_many_arguments)]
fn request_plan(
    key: &str,
    source_semantic: SemanticIdentity,
    request_semantic: SemanticIdentity,
    conditioned: Vec<String>,
    normalization: Vec<String>,
    plan: SharedPlan,
) -> SharedPlan {
    SharedPlan {
        schema: atlas_assembly::shared_plan::SCHEMA_SHARED_PLAN.into(),
        id: "request".into(),
        globals: BTreeMap::from([
            ("src".into(), scalar(0.0)),
            ("f".into(), scalar(2.0)),
        ]),
        nodes: vec![SharedNode {
            id: "r".into(),
            operation: "arithmetic.scale".into(),
            kind: atlas_assembly::shared_plan::NODE_KIND_CATALOG.into(),
            effect: "read".into(),
            inputs: BTreeMap::from([
                ("value".into(), "global:src".into()),
                ("factor".into(), "global:f".into()),
            ]),
            semantic_key: "request|std".into(),
            semantic: Some(request_semantic),
            output_schema: "atlas.value.scalar/1".into(),
        }],
        derivations: vec![SharedDerivation {
            target: "r".into(),
            source_key: key.into(),
            source_schema: "atlas.value.scalar/1".into(),
            source_semantic,
            source_global: "source".into(),
            plan,
            conditioned,
            normalization,
        }],
        roots: vec!["r".into()],
    }
}

#[test]
fn derived_hit_executes_explicit_derivation_and_records_chain() {
    let (catalog, cache, key) = cached_source();
    let request = request_plan(
        &key,
        identity("mean", "nats", "test", "1"),
        identity("std", "nats", "test", "1"),
        Vec::new(),
        vec!["derive".into()],
        derivation_plan("arithmetic.scale", "read"),
    );
    let run = run_shared_plan(&catalog, None, &request, &request.roots, Some(&cache)).unwrap();
    let step = &run.steps["r"];
    assert_eq!(step.status, "cached");
    assert_eq!(step.hit_kind.as_deref(), Some("derived"));
    assert_eq!(step.output.as_ref().unwrap().value, json!(10.0));
    let record = step.derivation.as_ref().expect("derivation record");
    assert_eq!(record.source_key, key);
    assert_eq!(record.l2_nodes, vec!["derive".to_string()]);
    assert!(record.gates.values().all(|passed| *passed), "{:?}", record.gates);
    let provenance = step.provenance.as_ref().unwrap();
    assert_eq!(provenance["kind"], "derived");
    assert_eq!(provenance["source_key"], key);
    let _ = std::fs::remove_file(cache);
}

#[test]
fn derived_hit_conditioning_makes_mismatched_condition_explicit() {
    let (catalog, cache, key) = cached_source();
    let request = request_plan(
        &key,
        identity("mean", "nats", "test", "1"),
        identity("std", "nats", "test", "2"),
        vec!["seed".into()],
        vec!["derive".into()],
        derivation_plan("arithmetic.scale", "read"),
    );
    let run = run_shared_plan(&catalog, None, &request, &request.roots, Some(&cache)).unwrap();
    assert_eq!(run.steps["r"].hit_kind.as_deref(), Some("derived"));
    assert_eq!(run.steps["r"].output.as_ref().unwrap().value, json!(10.0));
    let gates = &run.steps["r"].derivation.as_ref().unwrap().gates;
    assert_eq!(gates["condition"], true);
    let _ = std::fs::remove_file(cache);
}

fn assert_rejected(cache: &std::path::Path, catalog: &Catalog, request: &SharedPlan) {
    let run = run_shared_plan(catalog, None, request, &request.roots, Some(cache)).unwrap();
    let step = &run.steps["r"];
    assert_eq!(step.status, "ready", "{:?}", step.reason);
    assert_eq!(step.hit_kind.as_deref(), Some("computed"));
    assert!(step.derivation.is_none());
    assert_eq!(step.output.as_ref().unwrap().value, json!(0.0));
}

#[test]
fn derived_hit_rejects_unit_mismatch() {
    let (catalog, cache, key) = cached_source();
    let request = request_plan(
        &key,
        identity("mean", "nats", "test", "1"),
        identity("std", "bits", "test", "1"),
        Vec::new(),
        vec!["derive".into()],
        derivation_plan("arithmetic.scale", "read"),
    );
    assert_rejected(&cache, &catalog, &request);
    let _ = std::fs::remove_file(cache);
}

#[test]
fn derived_hit_rejects_uncontained_scope() {
    let (catalog, cache, key) = cached_source();
    let request = request_plan(
        &key,
        identity("mean", "nats", "test", "1"),
        identity("std", "nats", "train", "1"),
        Vec::new(),
        vec!["derive".into()],
        derivation_plan("arithmetic.scale", "read"),
    );
    assert_rejected(&cache, &catalog, &request);
    let _ = std::fs::remove_file(cache);
}

#[test]
fn derived_hit_rejects_unconditioned_condition_mismatch() {
    let (catalog, cache, key) = cached_source();
    let request = request_plan(
        &key,
        identity("mean", "nats", "test", "1"),
        identity("std", "nats", "test", "2"),
        Vec::new(),
        vec!["derive".into()],
        derivation_plan("arithmetic.scale", "read"),
    );
    assert_rejected(&cache, &catalog, &request);
    let _ = std::fs::remove_file(cache);
}

#[test]
fn derived_hit_rejects_unnormalized_estimator_mismatch() {
    let (catalog, cache, key) = cached_source();
    let request = request_plan(
        &key,
        identity("mean", "nats", "test", "1"),
        identity("std", "nats", "test", "1"),
        Vec::new(),
        Vec::new(),
        derivation_plan("arithmetic.scale", "read"),
    );
    assert_rejected(&cache, &catalog, &request);
    let _ = std::fs::remove_file(cache);
}

#[test]
fn derived_hit_rejects_action_or_unknown_derivation_node() {
    let (catalog, cache, key) = cached_source();
    let action = request_plan(
        &key,
        identity("mean", "nats", "test", "1"),
        identity("std", "nats", "test", "1"),
        Vec::new(),
        vec!["derive".into()],
        derivation_plan("arithmetic.scale", "write"),
    );
    assert_rejected(&cache, &catalog, &action);
    let _ = std::fs::remove_file(cache);

    let (catalog, cache, key) = cached_source();
    let unknown = request_plan(
        &key,
        identity("mean", "nats", "test", "1"),
        identity("std", "nats", "test", "1"),
        Vec::new(),
        vec!["derive".into()],
        derivation_plan("arithmetic.missing", "read"),
    );
    assert_rejected(&cache, &catalog, &unknown);
    let _ = std::fs::remove_file(cache);
}

#[test]
fn derived_hit_rejects_absent_source_key() {
    let (catalog, cache, _) = cached_source();
    let request = request_plan(
        "sha256:absent",
        identity("mean", "nats", "test", "1"),
        identity("std", "nats", "test", "1"),
        Vec::new(),
        vec!["derive".into()],
        derivation_plan("arithmetic.scale", "read"),
    );
    assert_rejected(&cache, &catalog, &request);
    let _ = std::fs::remove_file(cache);
}

#[test]
fn worker_operation_adapter_exposes_request_port_for_json_only_operations() {
    use atlas_assembly::{SharedWorkerExecutor, WorkerCall, WorkerOperationSpec};
    use std::sync::Arc;

    let bridge: SharedWorkerExecutor = Arc::new(|call: &WorkerCall| {
        assert_eq!(call.op, "paper_gauntlet");
        assert_eq!(call.output_schema, "atlas.specimen_operator_report/1");
        let request = &call.inputs["request"].value;
        assert_eq!(request["action"], "run_triplet");
        assert_eq!(request["spec"]["samples"], 12);
        Ok(TypedValue {
            schema: call.output_schema.clone(),
            value: json!({"action": "run_triplet"}),
        })
    });
    let mut catalog = Catalog::new();
    catalog.register_worker_operations(
        vec![WorkerOperationSpec {
            id: "worker.paper_gauntlet".into(),
            worker_op: "paper_gauntlet".into(),
            fixed_request: BTreeMap::new(),
            inputs: Vec::new(),
            output_schema: "atlas.specimen_operator_report/1".into(),
            description: "paper reproduction triplet".into(),
            read_only: true,
            deterministic: true,
            missing: None,
        }],
        bridge,
    ).expect("register paper worker");

    let operation = catalog.operation("worker.paper_gauntlet").expect("registered operation");
    assert_eq!(operation.inputs.len(), 1);
    assert_eq!(operation.inputs[0].name, "request");
    let result = catalog.invoke(
        "worker.paper_gauntlet",
        &BTreeMap::from([("request".into(), TypedValue {
            schema: "application/json".into(),
            value: json!({"action": "run_triplet", "spec": {"samples": 12}}),
        })]),
    );
    assert_eq!(result.status, atlas_assembly::ResultStatus::Ready, "{:?}", result.issues);
}

#[test]
fn worker_operation_adapter_executes_via_shared_plan_bridge() {
    use atlas_assembly::{
        run_shared_plan_with_options_and_bridge, SharedWorkerExecutor, WorkerCall,
        WorkerOperationSpec,
    };
    use std::sync::Arc;

    let bridge: SharedWorkerExecutor = Arc::new(|call: &WorkerCall| {
        assert!(call.op == "ping" || call.op == "worker.ping", "unexpected op: {}", call.op);
        assert_eq!(call.output_schema, "atlas.continuous_equivalence_report/1");
        Ok(TypedValue {
            schema: call.output_schema.clone(),
            value: json!({"ok": true, "echo": call.inputs.get("value").map(|v| v.value.clone())}),
        })
    });

    let mut catalog = Catalog::new();
    catalog.register_worker_operations(
        vec![WorkerOperationSpec {
            id: "worker.ping".into(),
            worker_op: "ping".into(),
            fixed_request: BTreeMap::new(),
            inputs: vec![atlas_assembly::Port {
                name: "value".into(),
                schema: "atlas.value.scalar/1".into(),
                description: "input scalar".into(),
                required: false,
            }],
            output_schema: "atlas.continuous_equivalence_report/1".into(),
            description: "ping probe".into(),
            read_only: true,
            deterministic: true,
            missing: None,
        }],
        bridge.clone(),
    );

    let mut direct_inputs = BTreeMap::new();
    direct_inputs.insert("value".into(), scalar(7.0));
    let direct = catalog.invoke("worker.ping", &direct_inputs);
    assert_eq!(direct.status, atlas_assembly::ResultStatus::Ready, "{:?}", direct.issues);
    assert_eq!(direct.output.as_ref().unwrap().value["echo"], json!(7.0));

    let mut inputs = BTreeMap::new();
    inputs.insert("value".into(), "global:ping".into());
    let mut globals = BTreeMap::new();
    globals.insert("ping".into(), scalar(7.0));

    let plan = SharedPlan {
        schema: atlas_assembly::SCHEMA_SHARED_PLAN.into(),
        id: "worker-bridge-test".into(),
        globals,
        nodes: vec![SharedNode {
            id: "w0".into(),
            operation: "worker.ping".into(),
            kind: atlas_assembly::shared_plan::NODE_KIND_WORKER.into(),
            effect: "read".into(),
            inputs,
            semantic_key: "worker.ping:v1".into(),
            semantic: None,
            output_schema: "atlas.continuous_equivalence_report/1".into(),
        }],
        derivations: Vec::new(),
        roots: vec!["w0".into()],
    };

    let run = run_shared_plan_with_options_and_bridge(
        &catalog,
        None,
        &plan,
        &plan.roots,
        None,
        None,
        Some(bridge.as_ref()),
    )
    .expect("worker node should execute via bridge");
    assert!(run.complete, "{:?}", run.steps);
    let out = run.steps["w0"].output.as_ref().expect("w0 output");
    assert_eq!(out.value["ok"], json!(true));
    assert_eq!(out.value["echo"], json!(7.0));
}

#[test]
fn catalog_promotes_discovered_formulas_and_compositions_live() {
    let mut catalog = Catalog::new();
    let promoted = catalog
        .promote_discovered_formulas(&[(
            "spectral_gap_test",
            "formula spectral_gap_test<u>(x: u[,]) -> u = max(eigvalsh(x)) - min(eigvalsh(x))",
            "spectral_gap",
        )])
        .expect("promote discovered formula");
    assert_eq!(promoted, vec!["math.discovered.spectral_gap_test".to_string()]);
    // Re-promoting identically is idempotent.
    let again = catalog
        .promote_discovered_formulas(&[(
            "spectral_gap_test",
            "formula spectral_gap_test<u>(x: u[,]) -> u = max(eigvalsh(x)) - min(eigvalsh(x))",
            "spectral_gap",
        )])
        .expect("idempotent promote");
    assert!(again.is_empty());

    let res = catalog.invoke(
        "math.discovered.spectral_gap_test",
        &BTreeMap::from([(
            "tensor".to_string(),
            TypedValue {
                schema: atlas_assembly::SCHEMA_VALUE_JSON.into(),
                value: json!({
                    "schema": atlas_assembly::SCHEMA_VALUE_JSON,
                    "subject": "synth:2x2",
                    "matrix": [[3.0, 0.0], [0.0, 1.0]]
                }),
            },
        )]),
    );
    assert_eq!(res.status, atlas_assembly::ResultStatus::Ready, "{:?}", res.issues);
    let val = res.output.expect("formula output").value["value"].as_f64().unwrap();
    assert!((val - 2.0).abs() < 1e-9, "expected 2.0, got {val}");

    catalog.register(Arithmetic);
    let def = atlas_assembly::CompositionDefinition {
        schema: atlas_assembly::SCHEMA_COMPONENT_DEFINITION.into(),
        id: "math.promoted_add_scale".into(),
        version: "1".into(),
        inputs: vec![
            atlas_assembly::Port {
                name: "x".into(),
                schema: "atlas.value.scalar/1".into(),
                description: "x".into(),
                required: true,
            },
            atlas_assembly::Port {
                name: "y".into(),
                schema: "atlas.value.scalar/1".into(),
                description: "y".into(),
                required: true,
            },
            atlas_assembly::Port {
                name: "k".into(),
                schema: "atlas.value.scalar/1".into(),
                description: "k".into(),
                required: true,
            },
        ],
        steps: vec![
            atlas_assembly::CompositionStep {
                id: "s0".into(),
                operation: "arithmetic.add".into(),
                inputs: BTreeMap::from([
                    (
                        "a".into(),
                        atlas_assembly::InputValue::Named {
                            name: "x".into(),
                            schema: "atlas.value.scalar/1".into(),
                        },
                    ),
                    (
                        "b".into(),
                        atlas_assembly::InputValue::Named {
                            name: "y".into(),
                            schema: "atlas.value.scalar/1".into(),
                        },
                    ),
                ]),
            },
            atlas_assembly::CompositionStep {
                id: "s1".into(),
                operation: "arithmetic.scale".into(),
                inputs: BTreeMap::from([
                    (
                        "value".into(),
                        atlas_assembly::InputValue::Step {
                            step: "s0".into(),
                            pointer: String::new(),
                            schema: "atlas.value.scalar/1".into(),
                        },
                    ),
                    (
                        "factor".into(),
                        atlas_assembly::InputValue::Named {
                            name: "k".into(),
                            schema: "atlas.value.scalar/1".into(),
                        },
                    ),
                ]),
            },
        ],
        outputs: vec!["s1".into()],
        locked_operations: BTreeMap::new(),
        typed_output: Some(atlas_assembly::TypedOutput {
            step: "s1".into(),
            schema: "atlas.value.scalar/1".into(),
        }),
    };
    assert_eq!(catalog.promote_composition(def.clone()).unwrap(), true);
    assert_eq!(catalog.promote_composition(def).unwrap(), false);
    let comp_res = catalog.invoke(
        "math.promoted_add_scale",
        &BTreeMap::from([
            ("x".into(), scalar(2.0)),
            ("y".into(), scalar(3.0)),
            ("k".into(), scalar(4.0)),
        ]),
    );
    assert_eq!(comp_res.status, atlas_assembly::ResultStatus::Ready, "{:?}", comp_res.issues);
    assert_eq!(comp_res.output.unwrap().value, json!(20.0));
}

#[test]
fn worker_operation_adapter_fixed_request_precedes_user_inputs() {
    use atlas_assembly::{SharedWorkerExecutor, WorkerCall, WorkerOperationSpec};
    use std::sync::Arc;

    let bridge: SharedWorkerExecutor = Arc::new(|call: &WorkerCall| {
        assert_eq!(call.op, "paper_gauntlet");
        assert_eq!(call.inputs["action"].value, json!("compose"));
        Ok(TypedValue {
            schema: call.output_schema.clone(),
            value: json!({"action": call.inputs["action"].value}),
        })
    });
    let mut catalog = Catalog::new();
    catalog
        .register_worker_operations(
            vec![WorkerOperationSpec {
                id: "worker.paper_gauntlet.compose".into(),
                worker_op: "paper_gauntlet".into(),
                fixed_request: BTreeMap::from([("action".into(), json!("compose"))]),
                inputs: vec![
                    atlas_assembly::Port {
                        name: "action".into(),
                        schema: "application/json".into(),
                        description: "optional caller override attempt".into(),
                        required: false,
                    },
                    atlas_assembly::Port {
                        name: "request".into(),
                        schema: "application/json".into(),
                        description: "request payload".into(),
                        required: false,
                    },
                ],
                output_schema: "atlas.specimen_operator_report/1".into(),
                description: "compose mode".into(),
                read_only: true,
                deterministic: true,
                missing: None,
            }],
            bridge,
        )
        .expect("register worker mode");

    let res = catalog.invoke(
        "worker.paper_gauntlet.compose",
        &BTreeMap::from([
            (
                "action".into(),
                TypedValue {
                    schema: "application/json".into(),
                    value: json!("registry"),
                },
            ),
            (
                "request".into(),
                TypedValue {
                    schema: "application/json".into(),
                    value: json!({"pipeline": "dpo_to_rmsnorm_stability"}),
                },
            ),
        ]),
    );
    assert_eq!(res.status, atlas_assembly::ResultStatus::Ready, "{:?}", res.issues);
    assert_eq!(res.output.unwrap().value["action"], json!("compose"));
}
