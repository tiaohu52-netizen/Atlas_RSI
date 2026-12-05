//! foundry 单轴孪生判据的测试：声明的轴是否真的进入了计算图。

use super::*;

// ---- foundry.axis_twins 三态 ----
#[test]
fn realized_axis_is_satisfied() {
    let collection = collect(
        &["axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.1",
            &realized_report(),
        )],
    );
    let evidence = line(&collection, "axis.norm_kind");
    assert_eq!(evidence.status, EVIDENCE_SATISFIED);
    assert_eq!(evidence.reference, "artifact:twins.1");
    assert!(collection.uncollected.is_empty());
    assert!(gate_evidence_collection_violations(&collection).is_empty());
}

#[test]
fn unrealized_axis_is_refuted_not_missing() {
    let collection = collect(
        &["axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.2",
            &unrealized_report(),
        )],
    );
    let evidence = line(&collection, "axis.norm_kind");
    assert_eq!(evidence.status, EVIDENCE_REFUTED);
    assert!(reason_of(&collection, "axis.norm_kind").contains("未进入计算图"));
    assert_eq!(collection.verdict_preview, VERDICT_REJECTED);
    assert!(gate_evidence_collection_violations(&collection).is_empty());
}

#[test]
fn report_without_the_declared_axis_is_missing() {
    let collection = collect(
        &["axis.moe"],
        vec![twins_source(
            "axis.moe",
            "moe",
            "artifact:twins.3",
            &realized_report(),
        )],
    );
    assert_eq!(line(&collection, "axis.moe").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "axis.moe").contains("孪生报告没有轴 moe 的对"));
}

#[test]
fn tampered_realized_flag_is_downgraded_to_missing() {
    let mut row = twin("norm_kind", false);
    row.realized = true; // 指纹相同却声称已实现
    let doc = twins(&["norm_kind"], vec![row]);
    let collection = collect(
        &["axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.bad",
            &doc,
        )],
    );
    assert_eq!(line(&collection, "axis.norm_kind").status, EVIDENCE_MISSING);
    let reason = reason_of(&collection, "axis.norm_kind");
    assert!(reason.contains("上游产物不自证"), "{reason}");
    assert!(reason.contains("重算"), "{reason}");
}

#[test]
fn unrealized_report_with_broken_metadata_is_missing_not_refuted() {
    let mut doc = unrealized_report();
    doc.spec_digest = "  ".into();
    let collection = collect(
        &["axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.bad",
            &doc,
        )],
    );
    assert_eq!(line(&collection, "axis.norm_kind").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "axis.norm_kind").contains("spec_digest"));
}

#[test]
fn mixed_report_judges_each_declared_axis_on_its_own_pairs() {
    let doc = twins(
        &["norm_kind", "moe"],
        vec![twin("norm_kind", true), twin("moe", false)],
    );
    let collection = collect(
        &["axis.norm_kind", "axis.moe"],
        vec![
            twins_source("axis.norm_kind", "norm_kind", "artifact:twins.4", &doc),
            twins_source("axis.moe", "moe", "artifact:twins.4", &doc),
        ],
    );
    assert_eq!(
        line(&collection, "axis.norm_kind").status,
        EVIDENCE_SATISFIED
    );
    assert_eq!(line(&collection, "axis.moe").status, EVIDENCE_REFUTED);
    assert_eq!(collection.counts.satisfied, 1);
    assert_eq!(collection.counts.refuted, 1);
    assert!(gate_evidence_collection_violations(&collection).is_empty());
}

#[test]
fn any_realized_pair_on_the_axis_satisfies_it() {
    let doc = twins(
        &["norm_kind"],
        vec![twin("norm_kind", true), {
            let mut second = twin("norm_kind", false);
            second.left_spec = "fictional_left_other".into();
            second.right_spec = "fictional_right_other".into();
            second
        }],
    );
    let collection = collect(
        &["axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.5",
            &doc,
        )],
    );
    assert_eq!(
        line(&collection, "axis.norm_kind").status,
        EVIDENCE_SATISFIED
    );
}

#[test]
fn unparseable_twins_artifact_is_missing() {
    let mut source = twins_source(
        "axis.norm_kind",
        "norm_kind",
        "artifact:twins.bad",
        &realized_report(),
    );
    source.artifact = json!({"schema": SCHEMA_FOUNDRY_AXIS_TWINS});
    let collection = collect(&["axis.norm_kind"], vec![source]);
    assert_eq!(line(&collection, "axis.norm_kind").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "axis.norm_kind").contains("上游产物不自证"));
}
