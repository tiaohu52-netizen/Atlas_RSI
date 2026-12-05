//! 篡改检测的测试：产物内嵌请求，任何逐字段手改都必须被违例核抓住。

use super::*;

#[test]
fn collected_evidence_feeds_the_existing_gate() {
    let collection = collect(
        &["axis.norm_kind", "equivalence"],
        vec![
            twins_source(
                "axis.norm_kind",
                "norm_kind",
                "artifact:twins.1",
                &realized_report(),
            ),
            divergence_source(
                "equivalence",
                "artifact:divergence.1",
                &equivalent_measurement(),
            ),
        ],
    );
    let verdict = crate::gate_proposal(GateProposalRequest {
        proposal: collection.request.proposal.clone(),
        evidence: collection.evidence.clone(),
        judge_false_accept: None,
        provenance: "test:gate".into(),
    })
    .expect("收集到的证据应当能直接喂门控");
    assert_eq!(verdict.value, collection.verdict_preview);
    assert_eq!(verdict.authority, IMPROVEMENT_AUTHORITY);
}

#[test]
fn collection_round_trips_through_json() {
    let collection = collect(
        &["axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.1",
            &realized_report(),
        )],
    );
    let value = serde_json::to_value(&collection).expect("产物应能序列化");
    let back: GateEvidenceCollection = serde_json::from_value(value).expect("产物应能读回");
    assert_eq!(back, collection);
    assert!(gate_evidence_collection_violations(&back).is_empty());
}

// ---- 违例核：篡改产物任一字段必违例 ----
fn tamper_fixture() -> GateEvidenceCollection {
    collect(
        &["axis.norm_kind", "equivalence"],
        vec![
            twins_source(
                "axis.norm_kind",
                "norm_kind",
                "artifact:twins.2",
                &unrealized_report(),
            ),
            divergence_source(
                "equivalence",
                "artifact:divergence.1",
                &equivalent_measurement(),
            ),
        ],
    )
}

#[test]
fn tampered_evidence_status_is_violation() {
    let mut collection = tamper_fixture();
    collection.evidence[0].status = EVIDENCE_SATISFIED.into();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("evidence[0].status")));
}

#[test]
fn tampered_evidence_reference_is_violation() {
    let mut collection = tamper_fixture();
    collection.evidence[1].reference = "artifact:forged".into();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("evidence[1].reference")));
}

#[test]
fn tampered_evidence_requirement_order_is_violation() {
    let mut collection = tamper_fixture();
    collection.evidence.swap(0, 1);
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("evidence[0].requirement")));
}

#[test]
fn dropped_evidence_line_is_violation() {
    let mut collection = tamper_fixture();
    collection.evidence.pop();
    let violations = gate_evidence_collection_violations(&collection);
    assert!(violations.iter().any(|item| item.contains("evidence 条数")));
}

#[test]
fn tampered_uncollected_reason_is_violation() {
    let mut collection = tamper_fixture();
    collection.uncollected[0].reason = "证据充分".into();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("uncollected[0].reason")));
}

#[test]
fn hidden_uncollected_requirement_is_violation() {
    let mut collection = tamper_fixture();
    collection.uncollected.clear();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("uncollected 条数")));
}

#[test]
fn tampered_counts_are_violations() {
    let mut collection = tamper_fixture();
    collection.counts.satisfied = 2;
    let violations = gate_evidence_collection_violations(&collection);
    assert!(violations
        .iter()
        .any(|item| item.contains("counts.satisfied")));
    assert!(violations.iter().any(|item| item.contains("不守恒")));
}

#[test]
fn tampered_verdict_preview_is_violation() {
    let mut collection = tamper_fixture();
    collection.verdict_preview = VERDICT_ACCEPTED_FOR_REVIEW.into();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("verdict_preview")));
}

#[test]
fn escalated_authority_is_violation() {
    let mut collection = tamper_fixture();
    collection.authority = "user_ratified".into();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("authority")));
}

#[test]
fn provenance_detached_from_the_request_is_violation() {
    let mut collection = tamper_fixture();
    collection.provenance = "test:other".into();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("provenance")));
}

#[test]
fn tampered_embedded_artifact_is_violation() {
    let mut collection = tamper_fixture();
    // 只改内嵌请求里的孪生指纹：判定必须随之复算，记录的 refuted 立刻对不上。
    collection.request.sources[0].artifact["pairs"][0]["right_fingerprint"] = json!("sha256:right");
    let violations = gate_evidence_collection_violations(&collection);
    assert!(
        violations
            .iter()
            .any(|item| item.contains("evidence[0].status")),
        "{violations:?}"
    );
}

#[test]
fn tampered_collection_schema_is_violation() {
    let mut collection = tamper_fixture();
    collection.schema = "atlas.gate_evidence_collection/9".into();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("schema")));
}

#[test]
fn unknown_evidence_status_is_violation() {
    let mut collection = tamper_fixture();
    collection.evidence[1].status = "probably".into();
    let violations = gate_evidence_collection_violations(&collection);
    assert!(violations.iter().any(|item| item.contains("未知")));
}
