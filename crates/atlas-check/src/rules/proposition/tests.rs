use super::*;
use atlas_proposition::{
    accept_reference, attack_proposition, crystallize_law, define_proposition, law_reference,
    order_laws, propose_revision, transfer_law, AcceptReferenceRequest, AttackRequest, AxisDecl,
    BudgetDecl, Counterexample, CrystallizeRequest, DefineRequest, Domain, Falsifier, Law,
    LawReference, Measurement, OrderLawsRequest, Proposition, ProposeRevisionRequest, Provenance,
    ReferenceRequest, Transfer, TransferRequest, AUTHORITY_USER_RATIFIED, AXIS_SUPPORT_COUNT,
};
use std::collections::BTreeMap;

fn proposition() -> Proposition {
    define_proposition(DefineRequest {
        id: "p1".into(),
        statement: "测试命题".into(),
        formula: "gap = f(x)".into(),
        domain: Domain { family: "toy".into(), axes: BTreeMap::new() },
        falsifier: Falsifier { measurement: "gap".into(), threshold: 0.1, direction: "abs_gt".into() },
    })
    .unwrap()
}

fn provenance() -> Provenance {
    Provenance { session: "s1".into(), operation: "proposition.attack".into() }
}

fn counterexample() -> Counterexample {
    attack_proposition(AttackRequest {
        proposition: proposition(),
        artifact: "a1".into(),
        artifact_digest: "sha256:abc".into(),
        measurement: Measurement { quantity: "gap".into(), value: 1.05, uncertainty: Some(0.02) },
        expected: 1.0,
        object_axes: Default::default(),
        provenance: provenance(),
    })
    .unwrap()
}

fn law() -> Law {
    crystallize_law(CrystallizeRequest {
        proposition: proposition(),
        counterexamples: vec![counterexample()],
        transfer: None,
    })
    .unwrap()
}

fn transfer() -> Transfer {
    transfer_law(TransferRequest {
        anchor: "anchor".into(),
        predicted: 2.0,
        measured: 2.2,
        uncertainty: Some(0.05),
    })
    .unwrap()
}

fn ratify(l: &Law) -> atlas_proposition::LawRatification {
    atlas_proposition::ratify_law(atlas_proposition::RatifyRequest {
        schema: atlas_proposition::SCHEMA_RATIFY_REQUEST.into(),
        law: l.clone(),
        adjudicator: "用户 A".into(),
        reference: "decision/2026-11-14#12".into(),
        code_version: "test-1".into(),
        provenance: provenance(),
    })
    .unwrap()
}

fn reference() -> LawReference {
    let mut l = law();
    l.authority = AUTHORITY_USER_RATIFIED.into();
    l.transfer = Some(transfer());
    let ratification = ratify(&l);
    law_reference(ReferenceRequest { law: l, ratification: Some(ratification), provenance: provenance() }).unwrap()
}

fn value<T: serde::Serialize>(item: &T) -> Value {
    serde_json::to_value(item).expect("serializes")
}

#[test]
fn intact_proposition_passes() {
    assert!(check_proposition_sound(&value(&proposition())).is_empty());
}

#[test]
fn bad_falsifier_direction_is_rejected() {
    let mut p = proposition();
    p.falsifier.direction = "sideways".into();
    let violations = check_proposition_sound(&value(&p));
    assert!(violations.iter().any(|v| v.message.contains("direction")), "{violations:?}");
}

#[test]
fn intact_counterexample_passes() {
    assert!(check_counterexample_sound(&value(&counterexample())).is_empty());
}

#[test]
fn tampered_verdict_is_rejected() {
    let mut c = counterexample();
    c.verdict = "refuted".into();
    let violations = check_counterexample_sound(&value(&c));
    assert!(violations.iter().any(|v| v.message.contains("复算")), "{violations:?}");
}

#[test]
fn intact_law_passes() {
    assert!(check_law_sound(&value(&law())).is_empty());
}

#[test]
fn empty_support_is_rejected() {
    let mut l = law();
    l.support.clear();
    let violations = check_law_sound(&value(&l));
    assert!(violations.iter().any(|v| v.message.contains("support")), "{violations:?}");
}

/// 旧 `/1` 规律可以反序列化，但 `law.sound` 不能只凭字符串 id 放行。
#[test]
fn law_without_recomputable_support_is_rejected() {
    let mut l = law();
    l.support_records.clear();
    let violations = check_law_sound(&value(&l));
    assert!(
        violations.iter().any(|v| v.message.contains("support_records 缺失")),
        "{violations:?}"
    );
}

#[test]
fn law_with_tampered_support_record_is_rejected() {
    let mut l = law();
    l.support_records[0].verdict = "refuted".into();
    let violations = check_law_sound(&value(&l));
    assert!(
        violations.iter().any(|v| v.message.contains("不是 survived") || v.message.contains("复算")),
        "{violations:?}"
    );
}

#[test]
fn intact_reference_passes() {
    assert!(check_law_reference_sound(&value(&reference())).is_empty());
}

#[test]
fn unratified_reference_is_rejected() {
    let mut r = reference();
    r.authority = "proposal".into();
    let violations = check_law_reference_sound(&value(&r));
    assert!(violations.iter().any(|v| v.message.contains("user_ratified")), "{violations:?}");
}

#[test]
fn intact_transfer_passes() {
    assert!(check_transfer_sound(&value(&transfer())).is_empty());
}

#[test]
fn negative_deviation_is_rejected() {
    let mut t = transfer();
    t.deviation = -0.1;
    let violations = check_transfer_sound(&value(&t));
    assert!(violations.iter().any(|v| v.message.contains("deviation")), "{violations:?}");
}

#[test]
fn unparseable_artifact_is_rejected() {
    let violations = check_proposition_sound(&serde_json::json!({"schema": "atlas.proposition/1"}));
    assert!(violations.iter().any(|v| v.message.contains("无法按")), "{violations:?}");
}

fn nll_proposition() -> Proposition {
    let mut p = proposition();
    p.id = "prop.nll".into();
    p.formula = "intervene.nll = f(x)".into();
    p.falsifier.measurement = "intervene.nll".into();
    p
}

fn acceptance() -> atlas_proposition::ReferenceAcceptance {
    accept_reference(AcceptReferenceRequest {
        reference: reference(),
        proposition: nll_proposition(),
        provenance: provenance(),
    })
    .unwrap()
}

#[test]
fn intact_acceptance_passes() {
    let a = acceptance();
    assert!(a.accepted);
    assert!(check_reference_acceptance_sound(&value(&a)).is_empty());
}

#[test]
fn tampered_accepted_flag_is_rejected() {
    let mut r = reference();
    r.domain = Domain {
        family: "toy".into(),
        axes: [("norm_kind".to_string(), vec!["rmsnorm".to_string()])].into_iter().collect(),
    };
    let mut a = accept_reference(AcceptReferenceRequest {
        reference: r,
        proposition: proposition(),
        provenance: provenance(),
    })
    .unwrap();
    assert!(!a.accepted);
    a.accepted = true;
    let violations = check_reference_acceptance_sound(&value(&a));
    assert!(violations.iter().any(|v| v.message.contains("域覆盖复算")), "{violations:?}");
}

fn refuted_counterexample() -> Counterexample {
    attack_proposition(AttackRequest {
        proposition: proposition(),
        artifact: "a_ref".into(),
        artifact_digest: "sha256:ref".into(),
        measurement: Measurement { quantity: "gap".into(), value: 2.0, uncertainty: Some(0.02) },
        expected: 1.0,
        object_axes: Default::default(),
        provenance: provenance(),
    })
    .unwrap()
}

fn revision() -> atlas_proposition::LawRevision {
    propose_revision(ProposeRevisionRequest {
        counterexample: refuted_counterexample(),
        proposition: proposition(),
        laws: vec![law()],
        budget: BudgetDecl { max_worlds: 1024, max_subsets: 1024 },
        provenance: Provenance { session: "s1".into(), operation: "proposition.propose_revision".into() },
    })
    .unwrap()
}

#[test]
fn intact_revision_passes() {
    let r = revision();
    assert_eq!(r.retracted, vec!["law.p1"]);
    assert!(check_law_revision_sound(&value(&r)).is_empty());
}

#[test]
fn tampered_retracted_is_rejected() {
    let mut r = revision();
    r.retracted = vec![];
    let violations = check_law_revision_sound(&value(&r));
    assert!(violations.iter().any(|v| v.message.contains("最大一致子集复算")), "{violations:?}");
}

#[test]
fn tampered_revision_authority_is_rejected() {
    let mut r = revision();
    r.authority = AUTHORITY_USER_RATIFIED.into();
    let violations = check_law_revision_sound(&value(&r));
    assert!(violations.iter().any(|v| v.message.contains("动作半环")), "{violations:?}");
}

fn quality_order() -> atlas_proposition::LawQualityOrder {
    let mut a = law();
    a.id = "law.a".into();
    a.support = vec!["p1@a1".into(), "p1@a2".into()];
    let mut second = counterexample();
    second.artifact = "a2".into();
    a.support_records.push(second);
    let mut b = law();
    b.id = "law.b".into();
    order_laws(OrderLawsRequest {
        laws: vec![a, b],
        axes: vec![AxisDecl {
            id: AXIS_SUPPORT_COUNT.into(),
            direction: "max".into(),
            quantum: 1.0,
            unit: None,
        }],
        domain_widths: BTreeMap::new(),
        view: "structure".into(),
        max_slices: Some(1024),
        check_budget: Some(1024),
        provenance: Provenance { session: "s1".into(), operation: "proposition.order_laws".into() },
    })
    .unwrap()
}

#[test]
fn intact_quality_order_passes() {
    let q = quality_order();
    assert_eq!(q.report.front, vec!["law.a"]);
    assert!(check_law_quality_order_sound(&value(&q)).is_empty());
}

#[test]
fn tampered_quality_front_is_rejected() {
    let mut q = quality_order();
    q.report.front = vec!["law.b".into()];
    let violations = check_law_quality_order_sound(&value(&q));
    assert!(violations.iter().any(|v| v.message.contains("复算")), "{violations:?}");
}

// ---- proposition.reference_evidence_sound ----

use atlas_proposition::{
    supply_reference_evidence, ReferenceEvidence, ReferenceEvidenceRequest,
    SCHEMA_REFERENCE_EVIDENCE_REQUEST,
};
use serde_json::json;

fn reference_evidence() -> ReferenceEvidence {
    let request: ReferenceEvidenceRequest = serde_json::from_value(json!({
        "schema": SCHEMA_REFERENCE_EVIDENCE_REQUEST,
        "envelope": {
            "schema": "atlas.answerable_envelope/1", "id": "scope.nll",
            "problem_family": "nll",
            "target_question": {"id": "q", "statement": "is nll available?"},
            "requirements": [{
                "id": "nll", "role": "measurement", "required": true,
                "identity": {"id": "nll", "quantity": "intervene.nll", "unit": "nll"},
                "accepted_statuses": ["ok", "referenced"]
            }],
            "predicate": {"has": {"statistic": "nll"}}
        },
        "evidence": {
            "schema": "atlas.evidence_summary/1", "id": "evidence.nll",
            "model": {"kind": "weights_sha256", "value": "aaaa"},
            "statistics": []
        },
        "supplies": [{
            "identity": {"id": "nll", "quantity": "intervene.nll", "unit": "nll"},
            "acceptance": acceptance(),
            "statistic": "nll"
        }],
        "provenance": provenance(),
    }))
    .unwrap();
    supply_reference_evidence(request).unwrap()
}

#[test]
fn intact_reference_evidence_passes() {
    let r = reference_evidence();
    let v = value(&r);
    assert_eq!(v["assessment"]["status"], json!("answerable"));
    assert_eq!(v["supplied"], json!(["nll"]));
    assert!(check_reference_evidence_sound(&v).is_empty());
}

#[test]
fn tampered_reference_evidence_supplied_is_rejected() {
    let mut r = reference_evidence();
    r.supplied = vec![];
    let violations = check_reference_evidence_sound(&value(&r));
    assert!(violations.iter().any(|v| v.message.contains("supplied")), "{violations:?}");
}

#[test]
fn tampered_reference_evidence_assessment_is_rejected() {
    let mut v = value(&reference_evidence());
    v["assessment"]["status"] = json!("insufficient");
    let violations = check_reference_evidence_sound(&v);
    assert!(violations.iter().any(|v| v.message.contains("assessment")), "{violations:?}");
}

#[test]
fn malformed_reference_evidence_is_rejected() {
    let violations =
        check_reference_evidence_sound(&json!({"schema": "atlas.reference_evidence/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}