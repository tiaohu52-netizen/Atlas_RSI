/// 种类识别（`detect_kind`）与数组类产物的聚合检查。
///
/// 这一张从 `tests.rs` 拆出来：`atlas-check` 的测试文件原本 800 行，任何一行新增
/// 都会撞结构的巨石文件闸门（`integration/tests/test_python_structure.py`）。
/// 拆的依据是关注点——这里只管「产物属于哪个种类」与「数组怎么聚合成一份报告」，
/// 轴/口径/单位那些语义规则在别的子模块里。

use super::*;

#[test]
fn detect_kind_reads_schema_field() {
    assert_eq!(detect_kind(&bundle_json()), Some(KIND_BUNDLE));
    assert_eq!(detect_kind(&scene_json()), Some(KIND_SCENE));
    assert_eq!(detect_kind(&snapshot_json()), Some(KIND_SNAPSHOT));
    assert_eq!(
        detect_kind(&json!({"done": {"n_rows": 1}})),
        Some(KIND_PROTOCOL)
    );
    assert_eq!(detect_kind(&json!({})), None);
}

#[test]
fn detect_kind_reads_prescribe_schema_field() {
    assert_eq!(
        detect_kind(&json!({"schema": "atlas.ideal/1"})),
        Some("ideal")
    );
    assert_eq!(
        detect_kind(&json!({"schema": "atlas.fitness/1"})),
        Some("fitness")
    );
    assert_eq!(detect_kind(&json!({"schema": "atlas.nope/1"})), None);
}

#[test]
fn detect_kind_reads_observation_plan_schema_field() {
    assert_eq!(
        detect_kind(&json!({"schema": "atlas.observation_plan/1"})),
        Some("observation_plan"),
    );
    assert_ne!(
        detect_kind(&json!({"schema": "atlas.observation_plan/1"})),
        Some("plan"),
        "观测计划不得复用作业图的种类"
    );
}

#[test]
fn detect_kind_reads_null_band_schema_field() {
    assert_eq!(
        detect_kind(&json!({"schema": "atlas.null_band/1"})),
        Some("null_band")
    );
}

#[test]
fn detect_kind_requires_homogeneous_arrays() {
    let same = json!([
        {"schema": "atlas.fitness/1"},
        {"schema": "atlas.fitness/1"}
    ]);
    assert_eq!(detect_kind(&same), Some("fitness"));
    let mixed = json!([
        {"schema": "atlas.fitness/1"},
        {"schema": "atlas.ideal/1"}
    ]);
    assert_eq!(detect_kind(&mixed), None);
    assert_eq!(detect_kind(&json!([])), None);
}

#[cfg(feature = "contract")]
#[test]
fn array_artifact_aggregates_item_checks() {
    let report = check_artifact("ideal", &json!([{}, {}]));
    assert!(!report.ok);
    let contract = report
        .checks
        .iter()
        .find(|entry| entry.name == "contract:ideal")
        .expect("数组应聚合出 contract:ideal");
    assert!(!contract.ok);
    assert!(contract
        .details
        .iter()
        .any(|detail| detail.contains("第 0 项")));
    assert!(contract
        .details
        .iter()
        .any(|detail| detail.contains("第 1 项")));
}

#[test]
fn fitness_train_without_hidden_drift_is_flagged() {
    let report = check_artifact("fitness", &json!({"verdict": "train", "drift_h": null}));
    assert_rule_fired(&report, ID_FITNESS_DRIFT);
}

#[test]
fn fitness_train_with_drift_or_other_verdict_is_quiet() {
    let with = check_artifact(
        "fitness",
        &json!({"verdict": "train", "drift_h": {"rel_drift_mid": 0.1}}),
    );
    assert!(entry_of(&with, ID_FITNESS_DRIFT).ok);
    let other = check_artifact(
        "fitness",
        &json!({"verdict": "needs_measurement", "drift_h": null}),
    );
    assert!(entry_of(&other, ID_FITNESS_DRIFT).ok);
}

#[test]
fn empty_array_artifact_fails_closed() {
    let report = check_artifact("fitness", &json!([]));
    assert!(!report.ok);
    assert!(report.checks[0].details[0].contains("空数组"));
}

#[cfg(feature = "contract")]
#[test]
fn prescribe_artifact_is_contract_checked_not_unverified() {
    // 空对象必然违反 ideal schema。契约层必须报「schema 违规」，
    // 而不是「未知 schema 类型」降级 —— 后者说明 schema 根本没被用上。
    let report = check_artifact("ideal", &json!({}));
    let contract = report
        .checks
        .iter()
        .find(|entry| entry.name == "contract:ideal")
        .expect("应该有 contract:ideal");
    assert!(!contract.ok, "空对象不能通过 ideal 契约");
    assert!(
        contract.details.iter().any(|d| d.contains("schema 违规")),
        "契约层应真正校验 schema：{:?}",
        contract.details
    );
    assert!(
        !contract.details.iter().any(|d| d.contains("降级")),
        "prescribe schema 不应再降级：{:?}",
        contract.details
    );
}
