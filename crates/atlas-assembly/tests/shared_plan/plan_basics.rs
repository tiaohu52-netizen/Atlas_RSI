//! 共享计划基础面：schema 区分、单元复用与持久缓存、动作与未知与非确定操作被拒、合并规则。

use super::*;
use atlas_assembly::{merge_shared_plans, run_shared_plan, Catalog};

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

