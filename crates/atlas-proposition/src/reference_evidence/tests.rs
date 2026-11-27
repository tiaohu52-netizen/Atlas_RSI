use super::*;
use crate::acceptance::{accept_reference, AcceptReferenceRequest};
use crate::contract::{
    Domain, Falsifier, LawReference, Proposition, AUTHORITY_USER_RATIFIED, DIRECTION_ABS_GT,
    SCHEMA_LAW_REFERENCE, SCHEMA_PROPOSITION, STATUS_PROPOSED,
};
use crate::ops::PropositionError;
use atlas_envelope::schema::{
    SCHEMA_ANSWERABLE_ENVELOPE, SCHEMA_ANSWERABLE_REQUEST, SCHEMA_EVIDENCE_SUMMARY,
};
use atlas_envelope::{
    CompareOp, ContentRef, EvidenceStatus, NumberRef, Predicate, StatisticIdentity, TargetQuestion,
};

fn domain(family: &str, axes: &[(&str, &[&str])]) -> Domain {
    Domain {
        family: family.into(),
        axes: axes
            .iter()
            .map(|(k, v)| (k.to_string(), v.iter().map(|s| s.to_string()).collect()))
            .collect(),
    }
}

fn acceptance(quantity: &str, accepted: bool) -> ReferenceAcceptance {
    let wide = domain("dense", &[("norm_kind", &["rmsnorm", "layernorm"])]);
    let narrow = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let (ref_dom, prop_dom) = if accepted { (wide, narrow) } else { (narrow, wide) };
    let req = AcceptReferenceRequest {
        reference: LawReference {
            schema: SCHEMA_LAW_REFERENCE.into(),
            law: format!("law.{quantity}"),
            formula: format!("{quantity} = f(x)"),
            domain: ref_dom,
            deviation: 0.01,
            uncertainty: 0.05,
            authority: AUTHORITY_USER_RATIFIED.into(),
            provenance: Provenance { session: "s".into(), operation: "proposition.reference".into() },
        },
        proposition: Proposition {
            schema: SCHEMA_PROPOSITION.into(),
            id: format!("prop.{quantity}"),
            statement: format!("{quantity} follows the law"),
            formula: format!("{quantity} = f(x)"),
            domain: prop_dom,
            falsifier: Falsifier {
                measurement: quantity.into(),
                threshold: 0.1,
                direction: DIRECTION_ABS_GT.into(),
            },
            status: STATUS_PROPOSED.into(),
            evidence: vec![],
        },
        provenance: Provenance { session: "s".into(), operation: "proposition.accept_reference".into() },
    };
    accept_reference(req).expect("produces acceptance")
}

fn identity(id: &str) -> StatisticIdentity {
    StatisticIdentity {
        id: id.into(),
        quantity: "intervene.nll".into(),
        unit: Some("nll".into()),
        estimator: Some("readout".into()),
        scope: None,
        pathway: None,
        condition: None,
        model: None,
    }
}

fn requirement(id: &str, statuses: &[&str], precision: Option<f64>) -> StatisticRequirement {
    StatisticRequirement {
        id: id.into(),
        role: "measurement".into(),
        required: true,
        identity: identity(id),
        accepted_statuses: statuses.iter().map(|s| s.to_string()).collect(),
        min_precision: precision.map(|value| NumberRef {
            value,
            unit: None,
            reference: None,
            declared_by: None,
        }),
        truncation: None,
    }
}

fn envelope(requirements: Vec<StatisticRequirement>, predicate: Predicate) -> AnswerableEnvelope {
    AnswerableEnvelope {
        schema: SCHEMA_ANSWERABLE_ENVELOPE.into(),
        id: "scope.nll".into(),
        problem_family: "nll".into(),
        target_question: TargetQuestion { id: "q".into(), statement: "is nll available?".into() },
        requirements,
        assumptions: vec![],
        predicate,
        invalidation: vec![],
    }
}

fn evidence(statistics: Vec<StatisticValue>) -> EvidenceSummary {
    EvidenceSummary {
        schema: SCHEMA_EVIDENCE_SUMMARY.into(),
        id: "evidence.nll".into(),
        model: ContentRef { kind: "weights_sha256".into(), value: "aaaa".into() },
        statistics,
    }
}

fn supply(acc: ReferenceAcceptance, statistic: &str) -> ReferenceSupply {
    ReferenceSupply {
        identity: Some(StatisticIdentity {
            id: statistic.into(),
            quantity: acc
                .falsifier
                .as_ref()
                .expect("accepted/rejected fixture carries a falsifier")
                .measurement
                .clone(),
            unit: Some("nll".into()),
            estimator: Some("readout".into()),
            scope: None,
            pathway: None,
            condition: None,
            model: None,
        }),
        truncation: None,
        acceptance: acc,
        statistic: statistic.into(),
    }
}

fn request(
    env: AnswerableEnvelope,
    ev: EvidenceSummary,
    supplies: Vec<ReferenceSupply>,
) -> ReferenceEvidenceRequest {
    ReferenceEvidenceRequest {
        schema: SCHEMA_REFERENCE_EVIDENCE_REQUEST.into(),
        envelope: env,
        evidence: ev,
        supplies,
        provenance: Provenance { session: "s".into(), operation: "proposition.reference_evidence".into() },
    }
}

fn has_env() -> AnswerableEnvelope {
    envelope(
        vec![requirement("nll", &["ok", "referenced"], None)],
        Predicate::Has { statistic: "nll".into() },
    )
}

fn valid_report() -> ReferenceEvidence {
    supply_reference_evidence(request(has_env(), evidence(vec![]), vec![supply(acceptance("intervene.nll", true), "nll")]))
        .expect("supplies")
}

#[test]
fn reference_supplies_missing_statistic_makes_answerable() {
    let env = has_env();
    let ev = evidence(vec![]);
    let original = assess_answerability(&AnswerableRequest {
        schema: SCHEMA_ANSWERABLE_REQUEST.into(),
        id: "orig".into(),
        envelope: env.clone(),
        evidence: ev.clone(),
    })
    .unwrap();
    assert_eq!(original.status, EvidenceStatus::Insufficient);
    let report = supply_reference_evidence(request(env, ev, vec![supply(acceptance("intervene.nll", true), "nll")])).unwrap();
    assert_eq!(report.supplied, vec!["nll".to_string()]);
    assert_eq!(report.assessment.status, EvidenceStatus::Answerable);
    assert_eq!(report.augmented.statistics.len(), 1);
    assert_eq!(report.augmented.statistics[0].status, REFERENCE_STATUS);
    assert!(reference_evidence_violations(&report).is_empty());
}

#[test]
fn reference_invents_no_value_compare_stays_undetermined() {
    let env = envelope(
        vec![requirement("nll", &["ok", "referenced"], None)],
        Predicate::Compare {
            statistic: "nll".into(),
            op: CompareOp::Lt,
            bound: NumberRef { value: 10.0, unit: Some("nll".into()), reference: None, declared_by: None },
        },
    );
    let report =
        supply_reference_evidence(request(env, evidence(vec![]), vec![supply(acceptance("intervene.nll", true), "nll")])).unwrap();
    assert_eq!(report.supplied, vec!["nll".to_string()]);
    assert!(report.augmented.statistics[0].value.is_none());
    assert_eq!(report.augmented.statistics[0].uncertainty, Some(0.05));
    assert_eq!(report.assessment.status, EvidenceStatus::Undetermined);
}

#[test]
fn declared_precision_still_gates_loose_reference() {
    let env = envelope(
        vec![requirement("nll", &["ok", "referenced"], Some(0.01))],
        Predicate::Has { statistic: "nll".into() },
    );
    let report =
        supply_reference_evidence(request(env, evidence(vec![]), vec![supply(acceptance("intervene.nll", true), "nll")])).unwrap();
    assert_eq!(report.supplied, vec!["nll".to_string()]);
    assert_eq!(report.assessment.status, EvidenceStatus::Insufficient);
    assert_eq!(report.assessment.blocked, vec!["nll".to_string()]);
}

#[test]
fn rejected_acceptance_supplies_nothing() {
    let report = supply_reference_evidence(request(
        has_env(),
        evidence(vec![]),
        vec![supply(acceptance("norm_scale", false), "nll")],
    ))
    .unwrap();
    assert!(report.supplied.is_empty());
    assert!(report.augmented.statistics.is_empty());
    assert_eq!(report.assessment.status, EvidenceStatus::Insufficient);
}

#[test]
fn direct_measurement_takes_precedence() {
    let measured = StatisticValue {
        identity: identity("nll"),
        status: "ok".into(),
        value: Some(4.5),
        uncertainty: None,
        truncation: None,
        evidence: None,
    };
    let report = supply_reference_evidence(request(
        has_env(),
        evidence(vec![measured]),
        vec![supply(acceptance("intervene.nll", true), "nll")],
    ))
    .unwrap();
    assert!(report.supplied.is_empty());
    assert_eq!(report.augmented.statistics.len(), 1);
    assert_eq!(report.augmented.statistics[0].value, Some(4.5));
    assert_eq!(report.assessment.status, EvidenceStatus::Answerable);
}

#[test]
fn undeclared_statistic_supply_is_error() {
    let req = request(has_env(), evidence(vec![]), vec![supply(acceptance("intervene.nll", true), "not_declared")]);
    assert!(supply_reference_evidence(req).is_err());
}

#[test]
fn duplicate_statistic_supply_is_error() {
    let req = request(
        has_env(),
        evidence(vec![]),
        vec![supply(acceptance("intervene.nll", true), "nll"), supply(acceptance("intervene.nll", true), "nll")],
    );
    assert!(supply_reference_evidence(req).is_err());
}

#[test]
fn reference_cannot_supply_a_statistic_with_a_different_quantity() {
    let req = request(
        has_env(),
        evidence(vec![]),
        vec![supply(acceptance("norm_scale", true), "nll")],
    );
    let err = supply_reference_evidence(req).unwrap_err();
    assert_eq!(err.code(), "invalid_input");
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("量名不一致")),
        "{err:?}"
    );
}

/// 把外来规律在供给处改标成 nll 也不行：量名必须能追回源记录的 falsifier。
#[test]
fn reference_cannot_relabel_a_foreign_law_as_nll() {
    let mut forged = supply(acceptance("norm_scale", true), "nll");
    forged.identity.as_mut().expect("fixture has identity").quantity = "intervene.nll".into();
    let err = supply_reference_evidence(request(has_env(), evidence(vec![]), vec![forged]))
        .unwrap_err();
    assert_eq!(err.code(), "invalid_input");
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("源记录")),
        "{err:?}"
    );
}

#[test]
fn missing_unit_is_not_supplied() {
    let mut loose = supply(acceptance("intervene.nll", true), "nll");
    loose.identity.as_mut().expect("fixture has identity").unit = None;
    let err =
        supply_reference_evidence(request(has_env(), evidence(vec![]), vec![loose])).unwrap_err();
    assert_eq!(err.code(), "invalid_input");
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("单位不一致")),
        "{err:?}"
    );
}

/// 旧 `/1` 请求可以缺 identity，但**已接纳**的供给不能靠缺失口径产生结论。
#[test]
fn accepted_supply_without_identity_is_rejected() {
    let mut bare = supply(acceptance("intervene.nll", true), "nll");
    bare.identity = None;
    let err =
        supply_reference_evidence(request(has_env(), evidence(vec![]), vec![bare])).unwrap_err();
    assert_eq!(err.code(), "invalid_input");
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("identity 缺失")),
        "{err:?}"
    );
}

/// 已接纳记录缺源记录 falsifier：量名无法追溯，不产生已判结论。
#[test]
fn accepted_supply_without_source_falsifier_is_rejected() {
    let mut bare = supply(acceptance("intervene.nll", true), "nll");
    bare.acceptance.falsifier = None;
    let err =
        supply_reference_evidence(request(has_env(), evidence(vec![]), vec![bare])).unwrap_err();
    assert_eq!(err.code(), "invalid_input");
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("falsifier 缺失")),
        "{err:?}"
    );
}

/// 条件口径（基线 / 干预臂）不同：同量也不是同一条读数。
#[test]
fn condition_caliber_mismatch_is_not_supplied() {
    let mut env = has_env();
    env.requirements[0].identity.condition = Some("baseline".into());
    let mut supply = supply(acceptance("intervene.nll", true), "nll");
    supply.identity.as_mut().expect("fixture has identity").condition = None;
    let err = supply_reference_evidence(request(env, evidence(vec![]), vec![supply])).unwrap_err();
    assert_eq!(err.code(), "invalid_input");
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("条件口径不一致")),
        "{err:?}"
    );
}

#[test]
fn reference_cannot_claim_the_target_truncation() {
    let mut env = has_env();
    env.requirements[0].truncation = Some("last-half".into());
    let bare = supply(acceptance("intervene.nll", true), "nll");
    let err = supply_reference_evidence(request(env.clone(), evidence(vec![]), vec![bare]))
        .unwrap_err();
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("截断语义不一致")),
        "{err:?}"
    );

    // 只有声明了同一截断语义，参照才可供给。
    let mut declared = supply(acceptance("intervene.nll", true), "nll");
    declared.truncation = Some("last-half".into());
    let report = supply_reference_evidence(request(env, evidence(vec![]), vec![declared])).unwrap();
    assert_eq!(report.supplied, vec!["nll".to_string()]);
}

#[test]
fn tampered_supplied_is_flagged() {
    let mut report = valid_report();
    report.supplied = vec![];
    let violations = reference_evidence_violations(&report);
    assert!(violations.iter().any(|m| m.contains("supplied")), "{violations:?}");
}

#[test]
fn tampered_assessment_is_flagged() {
    let mut report = valid_report();
    report.assessment.status = EvidenceStatus::Insufficient;
    let violations = reference_evidence_violations(&report);
    assert!(violations.iter().any(|m| m.contains("assessment")), "{violations:?}");
}

#[test]
fn tampered_augmented_is_flagged() {
    let mut report = valid_report();
    report.augmented.statistics.clear();
    let violations = reference_evidence_violations(&report);
    assert!(violations.iter().any(|m| m.contains("augmented")), "{violations:?}");
}

#[test]
fn tampered_acceptance_is_flagged() {
    let mut report = valid_report();
    report.request.supplies[0].acceptance.accepted = false;
    let violations = reference_evidence_violations(&report);
    assert!(violations.iter().any(|m| m.contains("域覆盖复算")), "{violations:?}");
}