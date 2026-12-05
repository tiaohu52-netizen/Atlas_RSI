use super::*;
use crate::artifacts::{ArtifactRef, LEVEL_MEASUREMENT, SCHEMA_ARTIFACT_REF};
use atlas_assembly_contract::{SharedNode, SharedStepResult, TypedValue};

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
        output: Some(TypedValue {
            schema: "atlas.value.scalar/1".into(),
            value: json!(value),
        }),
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
        schema: SCHEMA_PLAN_RECEIPT.into(),
        plan: plan(id),
        result: result(id),
        conditions: BTreeMap::from([("seed".to_string(), seed.to_string())]),
        execution_id: None,
        upstream: Vec::new(),
    }
}

fn versions() -> BTreeMap<String, String> {
    BTreeMap::from([
        ("arithmetic.add".to_string(), "v1".to_string()),
        ("arithmetic.scale".to_string(), "v1".to_string()),
    ])
}

#[test]
fn repeated_path_becomes_a_proposal_with_lineage() {
    let request = CrystallizeRequest {
        schema: SCHEMA_CRYSTALLIZE_REQUEST.into(),
        receipts: vec![receipt("r1", "1"), receipt("r2", "1")],
        threshold: 2,
        operation_versions: versions(),
    };
    let crystal = crystallize(&request);
    assert_eq!(crystal.candidates.len(), 1);
    let candidate = &crystal.candidates[0];
    assert_eq!(candidate.count, 2);
    assert_eq!(candidate.lineage.len(), 2);
    assert!(candidate.conditioned.is_empty());
    assert_eq!(candidate.composition.outputs, vec!["scaled".to_string()]);
    assert_eq!(candidate.composition.inputs.len(), 2);
    assert_eq!(candidate.composition.steps.len(), 2);
    assert!(candidate.composition.validate().is_ok());
    assert_eq!(
        candidate.composition.locked_operations["arithmetic.add"],
        "v1"
    );
}

#[test]
fn drifting_conditions_are_declared_not_absorbed() {
    let request = CrystallizeRequest {
        schema: SCHEMA_CRYSTALLIZE_REQUEST.into(),
        receipts: vec![receipt("r1", "1"), receipt("r2", "2")],
        threshold: 2,
        operation_versions: versions(),
    };
    let crystal = crystallize(&request);
    assert_eq!(crystal.candidates.len(), 1);
    assert_eq!(crystal.candidates[0].conditioned, vec!["seed".to_string()]);
    let values = &crystal.candidates[0].conditions["seed"];
    assert_eq!(values["1"], 1);
    assert_eq!(values["2"], 1);
}

#[test]
fn candidate_digest_is_the_shared_path_digest() {
    let request = CrystallizeRequest {
        schema: SCHEMA_CRYSTALLIZE_REQUEST.into(),
        receipts: vec![receipt("r1", "1"), receipt("r2", "1")],
        threshold: 2,
        operation_versions: versions(),
    };
    let crystal = crystallize(&request);
    let candidate = &crystal.candidates[0];
    assert_eq!(candidate.digest, path_digest(&candidate.path));
    assert!(candidate.path.starts_with('['));
}

#[test]
fn version_drift_splits_paths_instead_of_merging_them() {
    let mut other = receipt("r2", "1");
    other.plan.nodes[0].semantic_key = "sum|v2".into();
    let request = CrystallizeRequest {
        schema: SCHEMA_CRYSTALLIZE_REQUEST.into(),
        receipts: vec![receipt("r1", "1"), other],
        threshold: 1,
        operation_versions: versions(),
    };
    let crystal = crystallize(&request);
    assert_eq!(crystal.candidates.len(), 2);
    let counts: Vec<usize> = crystal.candidates.iter().map(|candidate| candidate.count).collect();
    assert_eq!(counts, vec![1, 1]);
}

#[test]
fn missing_versions_are_named_and_not_proposed() {
    let request = CrystallizeRequest {
        schema: SCHEMA_CRYSTALLIZE_REQUEST.into(),
        receipts: vec![receipt("r1", "1"), receipt("r2", "1")],
        threshold: 2,
        operation_versions: BTreeMap::new(),
    };
    let crystal = crystallize(&request);
    assert!(crystal.candidates.is_empty());
    assert_eq!(
        crystal.unresolved,
        vec!["arithmetic.add".to_string(), "arithmetic.scale".to_string()]
    );
}

#[test]
fn low_support_is_counted_not_emitted() {
    let request = CrystallizeRequest {
        schema: SCHEMA_CRYSTALLIZE_REQUEST.into(),
        receipts: vec![receipt("r1", "1")],
        threshold: 2,
        operation_versions: BTreeMap::new(),
    };
    let crystal = crystallize(&request);
    assert!(crystal.candidates.is_empty());
    assert_eq!(crystal.below_threshold, 1);
}

#[test]
fn incomplete_receipts_are_not_crystallized() {
    let mut bad = receipt("bad", "1");
    bad.result.complete = false;
    let request = CrystallizeRequest {
        schema: SCHEMA_CRYSTALLIZE_REQUEST.into(),
        receipts: vec![bad],
        threshold: 1,
        operation_versions: BTreeMap::new(),
    };
    let crystal = crystallize(&request);
    assert!(crystal.candidates.is_empty());
    assert_eq!(crystal.meta["skipped"], 1);
}

#[test]
fn a_real_shaped_receipt_carries_no_violations() {
    assert!(receipt_violations(&receipt("r1", "1")).is_empty());
}

#[test]
fn receipt_must_name_the_execution_it_reports() {
    let mut forged = receipt("r1", "1");
    forged.result.id = "some-other-run".into();
    let messages: Vec<String> = receipt_violations(&forged);
    assert!(
        messages
            .iter()
            .any(|message| message.contains("不是同一次执行")),
        "{messages:?}"
    );

    let mut missing_step = receipt("r1", "1");
    missing_step.result.steps.remove("sum");
    assert!(receipt_violations(&missing_step)
        .iter()
        .any(|message| message.contains("没有记录节点 `sum`")));

    let mut blank = receipt("r1", "1");
    blank.conditions.insert("split".into(), " ".into());
    assert!(!receipt_violations(&blank).is_empty());
}

#[test]
fn malformed_receipts_are_rejected_and_named_not_counted_as_support() {
    let mut forged = receipt("r1", "1");
    forged.schema = "atlas.shared_plan_receipt/0".into();
    let request = CrystallizeRequest {
        schema: SCHEMA_CRYSTALLIZE_REQUEST.into(),
        receipts: vec![receipt("r2", "1"), forged],
        threshold: 1,
        operation_versions: versions(),
    };
    let crystal = crystallize(&request);
    assert_eq!(crystal.candidates.len(), 1);
    assert_eq!(crystal.candidates[0].count, 1);
    let rejected = crystal
        .meta
        .get("rejected_receipts")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    assert_eq!(rejected.len(), 1);
    assert_eq!(rejected[0]["plan_id"], json!("r1"));
    assert!(rejected[0]["violations"]
        .as_array()
        .map(|items| !items.is_empty())
        .unwrap_or(false));
}

#[test]
fn same_execution_id_counts_once_and_distinct_ids_count_twice() {
    let mut first = receipt("r1", "1");
    first.execution_id = Some("exec-1".into());
    let mut first_retry = receipt("r1", "1");
    first_retry.execution_id = Some("exec-1".into());
    let mut second = receipt("r2", "1");
    second.execution_id = Some("exec-2".into());
    let crystal = crystallize(&CrystallizeRequest {
        schema: SCHEMA_CRYSTALLIZE_REQUEST.into(),
        // 重试重读同一执行（exec-1 两次）不是两次支持；两次独立执行（exec-1/exec-2）各计一次。
        receipts: vec![first, first_retry, second],
        threshold: 2,
        operation_versions: versions(),
    });
    assert_eq!(crystal.candidates.len(), 1);
    assert_eq!(crystal.candidates[0].count, 2);
    assert_eq!(crystal.meta["duplicate_execution_receipts"], 1);
}

#[test]
fn receipts_without_execution_id_keep_structural_identity() {
    let crystal = crystallize(&CrystallizeRequest {
        schema: SCHEMA_CRYSTALLIZE_REQUEST.into(),
        receipts: vec![receipt("r1", "1"), receipt("r1", "1")],
        threshold: 2,
        operation_versions: versions(),
    });
    assert_eq!(crystal.candidates.len(), 1);
    // 无执行身份的回执按内容摘要天然互异（结构身份），保留两份并在 meta 如实记 0 去重。
    assert_eq!(crystal.candidates[0].count, 2);
    assert_eq!(crystal.meta["duplicate_execution_receipts"], 0);
}

fn filled_digest(character: char) -> String {
    format!("sha256:{}", character.to_string().repeat(64))
}

fn artifact(digest: &str, id: &str) -> ArtifactRef {
    ArtifactRef {
        schema: SCHEMA_ARTIFACT_REF.into(),
        kind: "spectral".into(),
        level: LEVEL_MEASUREMENT.into(),
        precision: Some("P1".into()),
        digest: digest.into(),
        id: id.into(),
    }
}

#[test]
fn a_receipt_with_typed_upstream_is_sound() {
    let mut receipt = receipt("r1", "1");
    receipt.upstream = vec![artifact(&filled_digest('a'), "measurement.1")];
    assert!(
        receipt_violations(&receipt).is_empty(),
        "{:?}",
        receipt_violations(&receipt)
    );
}

#[test]
fn malformed_upstream_is_named_field_by_field() {
    let mut bad_digest = receipt("r1", "1");
    bad_digest.upstream = vec![artifact("sha256:abc", "measurement.1")];
    let messages = receipt_violations(&bad_digest);
    assert!(
        messages
            .iter()
            .any(|message| message.contains("upstream[0].digest")),
        "{messages:?}"
    );

    let mut bad_level = receipt("r1", "1");
    let mut bad_level_artifact = artifact(&filled_digest('a'), "measurement.1");
    bad_level_artifact.level = "L9".into();
    bad_level.upstream = vec![bad_level_artifact];
    let messages = receipt_violations(&bad_level);
    assert!(
        messages
            .iter()
            .any(|message| message.contains("upstream[0].level")),
        "{messages:?}"
    );

    let mut bad_precision = receipt("r1", "1");
    let mut bad_precision_artifact = artifact(&filled_digest('a'), "measurement.1");
    bad_precision_artifact.precision = Some("P9".into());
    bad_precision.upstream = vec![bad_precision_artifact];
    let messages = receipt_violations(&bad_precision);
    assert!(
        messages
            .iter()
            .any(|message| message.contains("upstream[0].precision")),
        "{messages:?}"
    );

    let mut empty_schema = receipt("r1", "1");
    let mut empty_schema_artifact = artifact(&filled_digest('a'), "measurement.1");
    empty_schema_artifact.schema = " ".into();
    empty_schema.upstream = vec![empty_schema_artifact];
    let messages = receipt_violations(&empty_schema);
    assert!(
        messages
            .iter()
            .any(|message| message.contains("upstream[0].schema 为空")),
        "{messages:?}"
    );
}

#[test]
fn upstream_digest_and_id_together_must_be_unique() {
    let mut receipt = receipt("r1", "1");
    receipt.upstream = vec![
        artifact(&filled_digest('a'), "measurement.1"),
        artifact(&filled_digest('a'), "measurement.1"),
    ];
    let messages = receipt_violations(&receipt);
    assert!(
        messages
            .iter()
            .any(|message| message.contains("upstream[1]")
                && message.contains("组合重复")),
        "{messages:?}"
    );
}

#[test]
fn old_receipts_without_upstream_deserialize_as_empty() {
    let value = serde_json::to_value(receipt("r1", "1")).expect("receipt serializes");
    assert!(
        value.get("upstream").is_none(),
        "空 upstream 不应写入序列化：{value}"
    );
    let parsed: PlanReceipt = serde_json::from_value(value).expect("old receipt parses");
    assert!(parsed.upstream.is_empty());
}

#[test]
fn duplicate_execution_ids_cannot_forge_threshold_support() {
    let mut first = receipt("r1", "1");
    first.execution_id = Some("exec-1".into());
    let mut retry = receipt("r1", "1");
    retry.execution_id = Some("exec-1".into());
    let crystal = crystallize(&CrystallizeRequest {
        schema: SCHEMA_CRYSTALLIZE_REQUEST.into(),
        receipts: vec![first, retry],
        threshold: 2,
        operation_versions: versions(),
    });
    // 去重后只剩一次执行：不得凑够阈值，也不得产出通不过 crystal.lineage 的候选。
    assert!(crystal.candidates.is_empty());
    assert_eq!(crystal.below_threshold, 1);
    assert_eq!(crystal.meta["duplicate_execution_receipts"], 1);
}

#[test]
fn distinct_execution_ids_still_meet_the_threshold() {
    let mut first = receipt("r1", "1");
    first.execution_id = Some("exec-1".into());
    let mut second = receipt("r2", "1");
    second.execution_id = Some("exec-2".into());
    let crystal = crystallize(&CrystallizeRequest {
        schema: SCHEMA_CRYSTALLIZE_REQUEST.into(),
        receipts: vec![first, second],
        threshold: 2,
        operation_versions: versions(),
    });
    assert_eq!(crystal.candidates.len(), 1);
    assert_eq!(crystal.candidates[0].count, 2);
    assert_eq!(crystal.below_threshold, 0);
}

#[test]
fn lineage_support_is_the_receipt_upstream() {
    let first_artifact = artifact(&filled_digest('b'), "measurement.2");
    let second_artifact = artifact(&filled_digest('c'), "measurement.3");
    let mut first = receipt("r1", "1");
    first.upstream = vec![first_artifact.clone()];
    let mut second = receipt("r2", "1");
    second.upstream = vec![second_artifact.clone()];
    let crystal = crystallize(&CrystallizeRequest {
        schema: SCHEMA_CRYSTALLIZE_REQUEST.into(),
        receipts: vec![first, second],
        threshold: 2,
        operation_versions: versions(),
    });
    assert_eq!(crystal.candidates.len(), 1);
    let candidate = &crystal.candidates[0];
    assert_eq!(candidate.lineage[0].support, vec![first_artifact]);
    assert_eq!(candidate.lineage[1].support, vec![second_artifact]);
}

#[test]
fn composition_id_carries_the_full_path_digest_body() {
    let digest = path_digest("nodes/sum");
    let id = composition_id(&digest);
    let body = id.strip_prefix("crystal.").expect("crystal id prefix");
    assert_eq!(body, digest.trim_start_matches("sha256:"));
    assert_eq!(body.len(), 64, "crystal id body must stay at sha256 width: {id}");
    assert!(
        body.bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()),
        "crystal id body must be lowercase hex: {id}"
    );
}
