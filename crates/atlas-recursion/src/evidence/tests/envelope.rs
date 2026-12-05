//! envelope 声明级可答性判据的测试：它只回答证据够不够，永不反驳主张。

use super::*;

// ---- envelope.assess 三态（永不 refuted）----
#[test]
fn answerable_envelope_is_satisfied() {
    let assessment = answerable_assessment();
    assert_eq!(assessment.status, EvidenceStatus::Answerable);
    let collection = collect(
        &["envelope"],
        vec![assess_source("envelope", "artifact:assess.1", &assessment)],
    );
    assert_eq!(line(&collection, "envelope").status, EVIDENCE_SATISFIED);
    assert!(gate_evidence_collection_violations(&collection).is_empty());
}

#[test]
fn insufficient_envelope_is_missing_and_never_refuted() {
    let assessment = insufficient_assessment();
    assert_eq!(assessment.status, EvidenceStatus::Insufficient);
    let collection = collect(
        &["envelope"],
        vec![assess_source("envelope", "artifact:assess.2", &assessment)],
    );
    assert_eq!(line(&collection, "envelope").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "envelope").contains("insufficient"));
    assert_eq!(collection.counts.refuted, 0);
}

#[test]
fn undetermined_envelope_is_missing() {
    let assessment = undetermined_assessment();
    assert_eq!(assessment.status, EvidenceStatus::Undetermined);
    let collection = collect(
        &["envelope"],
        vec![assess_source("envelope", "artifact:assess.3", &assessment)],
    );
    assert_eq!(line(&collection, "envelope").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "envelope").contains("undetermined"));
}

#[test]
fn invalid_envelope_is_missing_not_refuted() {
    let assessment = invalid_assessment();
    assert_eq!(assessment.status, EvidenceStatus::Invalid);
    let collection = collect(
        &["envelope"],
        vec![assess_source("envelope", "artifact:assess.4", &assessment)],
    );
    assert_eq!(line(&collection, "envelope").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "envelope").contains("invalid"));
    assert_eq!(collection.counts.refuted, 0);
}

#[test]
fn envelope_status_tampering_is_downgraded_to_missing() {
    let mut assessment = answerable_assessment();
    assessment.satisfied.clear(); // 记录与内嵌声明脱节
    let collection = collect(
        &["envelope"],
        vec![assess_source(
            "envelope",
            "artifact:assess.bad",
            &assessment,
        )],
    );
    assert_eq!(line(&collection, "envelope").status, EVIDENCE_MISSING);
    let reason = reason_of(&collection, "envelope");
    assert!(reason.contains("上游产物不自证"), "{reason}");
    assert!(reason.contains("satisfied"), "{reason}");
}

#[test]
fn envelope_claiming_answerable_against_emptied_evidence_is_missing() {
    let mut assessment = answerable_assessment();
    assessment.request.evidence.statistics.clear();
    let collection = collect(
        &["envelope"],
        vec![assess_source(
            "envelope",
            "artifact:assess.bad",
            &assessment,
        )],
    );
    assert_eq!(line(&collection, "envelope").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "envelope").contains("复算为 `insufficient`"));
}

#[test]
fn envelope_artifact_without_embedded_request_is_missing() {
    let mut source = assess_source("envelope", "artifact:assess.bad", &answerable_assessment());
    source.artifact = json!({
        "schema": atlas_envelope::schema::SCHEMA_EVIDENCE_ASSESSMENT,
        "id": "x.assessment",
        "envelope": "scope.nll",
        "status": "answerable",
        "caveat": "自述",
        "provenance": {}
    });
    let collection = collect(&["envelope"], vec![source]);
    assert_eq!(line(&collection, "envelope").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "envelope").contains("上游产物不自证"));
}
