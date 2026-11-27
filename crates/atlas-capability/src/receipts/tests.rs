use super::*;
use atlas_assembly_contract::{
    SharedNode, SharedPlan, SharedPlanResult, SharedStepResult, TypedValue,
};
use serde_json::json;

fn scalar(value: f64) -> TypedValue {
    TypedValue {
        schema: "atlas.value.scalar/1".into(),
        value: json!(value),
    }
}

fn node(id: &str, operation: &str, inputs: &[(&str, &str)], key: &str) -> SharedNode {
    SharedNode {
        id: id.into(),
        operation: operation.into(),
        kind: atlas_assembly_contract::shared_plan::NODE_KIND_CATALOG.into(),
        effect: "read".into(),
        inputs: inputs
            .iter()
            .map(|(role, source)| (role.to_string(), source.to_string()))
            .collect(),
        semantic_key: key.into(),
        semantic: None,
        output_schema: "atlas.value.scalar/1".into(),
    }
}

fn plan(id: &str) -> SharedPlan {
    SharedPlan {
        schema: "atlas.shared_plan/1".into(),
        id: id.into(),
        globals: BTreeMap::from([
            ("a".to_string(), scalar(2.0)),
            ("b".to_string(), scalar(3.0)),
        ]),
        nodes: vec![
            node(
                "sum",
                "arithmetic.add",
                &[("a", "global:a"), ("b", "global:b")],
                "sum|v1",
            ),
            node(
                "scaled",
                "arithmetic.scale",
                &[("value", "cell:sum"), ("factor", "global:a")],
                "scaled|v1",
            ),
        ],
        derivations: Vec::new(),
        roots: vec!["scaled".into()],
    }
}

fn step(operation: &str, value: f64) -> SharedStepResult {
    SharedStepResult {
        status: "ready".into(),
        operation: operation.into(),
        provenance: None,
        output: Some(scalar(value)),
        key: None,
        reason: None,
        hit_kind: Some("computed".into()),
        derivation: None,
    }
}

fn result(id: &str) -> SharedPlanResult {
    SharedPlanResult {
        schema: "atlas.shared_plan_result/1".into(),
        id: id.into(),
        complete: true,
        evaluations: 2,
        cache_hits: 0,
        steps: BTreeMap::from([
            ("sum".to_string(), step("arithmetic.add", 5.0)),
            ("scaled".to_string(), step("arithmetic.scale", 10.0)),
        ]),
        roots: vec!["scaled".into()],
        root_schemas: BTreeMap::from([(
            "scaled".to_string(),
            "atlas.value.scalar/1".to_string(),
        )]),
        source_session: None,
        input_sources: BTreeMap::new(),
        code_version: None,
    }
}

fn receipt(id: &str, seed: &str) -> PlanReceipt {
    PlanReceipt {
        schema: crate::SCHEMA_PLAN_RECEIPT.into(),
        plan: plan(id),
        result: result(id),
        conditions: BTreeMap::from([("seed".to_string(), seed.to_string())]),
        execution_id: None,
        upstream: Vec::new(),
    }
}

fn source(source_ref: &str, receipt: PlanReceipt) -> ReceiptSource {
    ReceiptSource {
        source_ref: source_ref.into(),
        receipt,
    }
}

fn request(sources: Vec<ReceiptSource>, filter: ReceiptFilter) -> ReceiptCollectionRequest {
    ReceiptCollectionRequest {
        schema: SCHEMA_RECEIPT_COLLECTION_REQUEST.into(),
        sources,
        filter,
        provenance: "test:receipts".into(),
    }
}

fn collect(sources: Vec<ReceiptSource>, filter: ReceiptFilter) -> ReceiptCollection {
    collect_receipts(request(sources, filter)).expect("收集应当成功")
}

#[test]
fn same_content_from_two_sources_is_one_witness() {
    let first = receipt("r1", "1");
    let digest = receipt_digest(&first).unwrap();
    let collection = collect(
        vec![
            source("inline:run-a", first.clone()),
            source(&format!("store:{digest}"), first),
        ],
        ReceiptFilter::default(),
    );
    assert_eq!(collection.witnesses.len(), 1);
    let witness = &collection.witnesses[0];
    assert_eq!(witness.digest, digest);
    assert_eq!(witness.occurrences, 2);
    assert_eq!(witness.source_refs, vec!["inline:run-a".to_string(), format!("store:{digest}")]);
    assert_eq!(witness.store_digest_verified, Some(true));
    assert_eq!(collection.duplicates.len(), 1);
    assert_eq!(collection.duplicates[0].occurrences, 2);
    assert_eq!(
        collection.counts,
        CollectionCounts {
            supplied: 2,
            rejected: 0,
            filtered_out: 0,
            unique: 1,
            duplicate_extra: 1,
        }
    );
    assert!(receipt_collection_violations(&collection).is_empty());
}

#[test]
fn different_conditions_are_different_executions() {
    let collection = collect(
        vec![
            source("inline:a", receipt("r1", "1")),
            source("inline:b", receipt("r1", "2")),
        ],
        ReceiptFilter::default(),
    );
    assert_eq!(collection.witnesses.len(), 2);
    assert!(collection.duplicates.is_empty());
    assert_eq!(collection.counts.unique, 2);
    assert_eq!(collection.counts.duplicate_extra, 0);
    assert!(collection.witnesses[0].digest < collection.witnesses[1].digest);
}

#[test]
fn invalid_receipt_is_rejected_by_name() {
    let mut broken = receipt("r1", "1");
    broken.result.id = "other".into();
    let collection = collect(
        vec![source("inline:broken", broken), source("inline:ok", receipt("r2", "1"))],
        ReceiptFilter::default(),
    );
    assert_eq!(collection.rejected.len(), 1);
    assert_eq!(collection.rejected[0].source_ref, "inline:broken");
    assert!(!collection.rejected[0].reasons.is_empty());
    assert_eq!(collection.counts.unique, 1);
    assert_eq!(collection.counts.rejected, 1);
    assert!(receipt_collection_violations(&collection).is_empty());
}

#[test]
fn store_digest_mismatch_is_rejected() {
    let collection = collect(
        vec![source("store:0000000000000000", receipt("r1", "1"))],
        ReceiptFilter::default(),
    );
    assert_eq!(collection.witnesses.len(), 0);
    assert_eq!(collection.rejected.len(), 1);
    assert!(collection.rejected[0]
        .reasons
        .iter()
        .any(|reason| reason.contains("内容地址")));
}

#[test]
fn inline_source_is_not_claimed_store_verified() {
    let collection = collect(
        vec![source("session:s1#0", receipt("r1", "1"))],
        ReceiptFilter::default(),
    );
    assert_eq!(collection.witnesses[0].store_digest_verified, None);
}

#[test]
fn filter_selects_by_plan_id_and_condition_subset() {
    let collection = collect(
        vec![
            source("inline:a", receipt("r1", "1")),
            source("inline:b", receipt("r1", "2")),
            source("inline:c", receipt("r2", "1")),
        ],
        ReceiptFilter {
            plan_ids: vec!["r1".into()],
            roots: Vec::new(),
            conditions: BTreeMap::from([("seed".to_string(), "1".to_string())]),
        },
    );
    assert_eq!(collection.counts.unique, 1);
    assert_eq!(collection.counts.filtered_out, 2);
    assert_eq!(collection.witnesses[0].plan_id, "r1");
    assert_eq!(collection.witnesses[0].conditions["seed"], "1");
}

#[test]
fn filter_roots_match_any_declared_root() {
    let filter = ReceiptFilter {
        plan_ids: Vec::new(),
        roots: vec!["scaled".into()],
        conditions: BTreeMap::new(),
    };
    let matched = collect(vec![source("inline:a", receipt("r1", "1"))], filter.clone());
    assert_eq!(matched.counts.unique, 1);
    let unmatched = collect(
        vec![source("inline:a", receipt("r1", "1"))],
        ReceiptFilter {
            roots: vec!["absent".into()],
            ..filter
        },
    );
    assert_eq!(unmatched.counts.unique, 0);
    assert_eq!(unmatched.counts.filtered_out, 1);
}

#[test]
fn missing_condition_key_filters_out_instead_of_guessing() {
    let collection = collect(
        vec![source("inline:a", receipt("r1", "1"))],
        ReceiptFilter {
            plan_ids: Vec::new(),
            roots: Vec::new(),
            conditions: BTreeMap::from([("split".to_string(), "held_out".to_string())]),
        },
    );
    assert_eq!(collection.counts.unique, 0);
    assert_eq!(collection.counts.filtered_out, 1);
}

#[test]
fn empty_sources_is_honest_empty() {
    let collection = collect(Vec::new(), ReceiptFilter::default());
    assert!(collection.witnesses.is_empty());
    assert!(collection.rejected.is_empty());
    assert_eq!(collection.counts, CollectionCounts::default());
    assert!(receipt_collection_violations(&collection).is_empty());
}

#[test]
fn tampered_counts_are_violations() {
    let mut collection = collect(
        vec![source("inline:a", receipt("r1", "1"))],
        ReceiptFilter::default(),
    );
    collection.counts.unique = 7;
    let violations = receipt_collection_violations(&collection);
    assert!(violations.iter().any(|item| item.contains("counts")));
    assert!(violations.iter().any(|item| item.contains("计数不守恒")));
}

#[test]
fn tampered_witness_digest_is_violations() {
    let mut collection = collect(
        vec![source("inline:a", receipt("r1", "1"))],
        ReceiptFilter::default(),
    );
    collection.witnesses[0].digest = "f".repeat(64);
    assert!(!receipt_collection_violations(&collection).is_empty());
}

#[test]
fn swapped_receipt_content_is_violations() {
    let mut collection = collect(
        vec![source("inline:a", receipt("r1", "1"))],
        ReceiptFilter::default(),
    );
    collection.witnesses[0].receipt = receipt("r2", "9");
    let violations = receipt_collection_violations(&collection);
    assert!(violations.iter().any(|item| item.contains("witness")));
}

#[test]
fn dropped_rejected_entry_is_violations() {
    let mut broken = receipt("r1", "1");
    broken.result.id = "other".into();
    let mut collection = collect(
        vec![source("inline:broken", broken)],
        ReceiptFilter::default(),
    );
    collection.rejected.clear();
    assert!(!receipt_collection_violations(&collection).is_empty());
}

#[test]
fn digest_is_independent_of_json_key_order() {
    let original = receipt("r1", "1");
    let value = serde_json::to_value(&original).unwrap();
    let map = value.as_object().expect("回执是对象");
    let keys: Vec<String> = map.keys().cloned().collect();
    let mut reversed = serde_json::Map::new();
    for key in keys.into_iter().rev() {
        reversed.insert(key.clone(), map[&key].clone());
    }
    let reordered: PlanReceipt = serde_json::from_value(Value::Object(reversed)).unwrap();
    assert_eq!(
        receipt_digest(&original).unwrap(),
        receipt_digest(&reordered).unwrap()
    );
}

#[test]
fn receipts_of_returns_unique_receipts_in_digest_order() {
    let collection = collect(
        vec![
            source("inline:a", receipt("r1", "1")),
            source("inline:b", receipt("r1", "1")),
            source("inline:c", receipt("r2", "2")),
        ],
        ReceiptFilter::default(),
    );
    let receipts = receipts_of(&collection);
    assert_eq!(receipts.len(), 2);
    let digests: Vec<String> = receipts
        .iter()
        .map(|item| receipt_digest(item).unwrap())
        .collect();
    assert_eq!(digests[0], collection.witnesses[0].digest);
    assert_eq!(digests[1], collection.witnesses[1].digest);
}

#[test]
fn empty_source_ref_is_refused() {
    let error = collect_receipts(request(
        vec![source("  ", receipt("r1", "1"))],
        ReceiptFilter::default(),
    ))
    .expect_err("空来源地址必须被拒");
    assert!(error.reason().contains("source_ref"));
}

#[test]
fn wrong_request_schema_is_refused() {
    let mut req = request(vec![source("inline:a", receipt("r1", "1"))], ReceiptFilter::default());
    req.schema = "atlas.receipt_collection/1".into();
    assert!(collect_receipts(req).is_err());
}
