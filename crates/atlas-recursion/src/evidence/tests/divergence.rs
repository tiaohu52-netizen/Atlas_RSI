//! equivalence 前向分歧判据的测试：等价、不等价、未判定与不自证。

use super::*;

// ---- equivalence.divergence 三态 ----
#[test]
fn equivalent_divergence_is_satisfied() {
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.1",
            &equivalent_measurement(),
        )],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_SATISFIED);
    assert_eq!(collection.verdict_preview, VERDICT_ACCEPTED_FOR_REVIEW);
    assert!(gate_evidence_collection_violations(&collection).is_empty());
}

#[test]
fn non_equivalent_divergence_is_refuted() {
    let measurement = divergent_measurement();
    assert_eq!(measurement.equivalence_verdict, DIVERGENCE_NON_EQUIVALENT);
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.2",
            &measurement,
        )],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_REFUTED);
    assert!(reason_of(&collection, "equivalence").contains(DIVERGENCE_NON_EQUIVALENT));
    assert_eq!(collection.verdict_preview, VERDICT_REJECTED);
}

#[test]
fn undetermined_divergence_is_missing() {
    let measurement = undetermined_measurement();
    assert_eq!(measurement.status, "undetermined");
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.3",
            &measurement,
        )],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_MISSING);
    let reason = reason_of(&collection, "equivalence");
    assert!(reason.contains("缺 eps_eq"), "{reason}");
}

#[test]
fn unknown_verdict_never_passes_as_equivalence() {
    let mut measurement = equivalent_measurement();
    measurement.equivalence_verdict = "equivalent".into(); // 上游词表里没有这个词
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.bad",
            &measurement,
        )],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "equivalence").contains("verdict 复算不一致"));
}

#[test]
fn ready_status_with_undetermined_verdict_is_not_self_attesting() {
    let mut measurement = undetermined_measurement();
    measurement.status = DIVERGENCE_READY.into(); // 只改状态，不改结论
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.bad",
            &measurement,
        )],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_MISSING);
    let reason = reason_of(&collection, "equivalence");
    assert!(reason.contains("上游产物不自证"), "{reason}");
    assert!(reason.contains("status 不得为 ready"), "{reason}");
}

#[test]
fn tampered_fd_mean_outside_the_sequence_range_is_missing() {
    let mut measurement = equivalent_measurement();
    measurement.fd_mean = 0.5; // 逐条 fd 全为 0
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.bad",
            &measurement,
        )],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "equivalence").contains("fd_mean"));
}

#[test]
fn unknown_divergence_status_is_missing() {
    let mut measurement = equivalent_measurement();
    measurement.status = "ok".into();
    measurement.reasons = vec!["自报状态".into()];
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.bad",
            &measurement,
        )],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "equivalence").contains("未知 status"));
}
