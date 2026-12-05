//! 显式推导面：命中即执行推导并记录链，条件、单位、范围与归一化不匹配即拒。

use super::*;
use atlas_assembly::shared_plan::{SemanticIdentity, SharedDerivation};
use atlas_assembly::{run_shared_plan, Catalog};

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

