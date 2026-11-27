use super::*;
use crate::contract::{Domain, Falsifier};
use crate::ops::{define_proposition, crystallize_law, DefineRequest, CrystallizeRequest};
use crate::contract::{Measurement, Provenance};
use crate::{AttackRequest, ReferenceRequest};
use crate::ops::{attack_proposition, law_reference};
use std::collections::BTreeMap;

fn provenance() -> Provenance {
    Provenance { session: "s1".into(), operation: "proposition.ratify".into() }
}

fn ratified_law() -> Law {
    let proposition = define_proposition(DefineRequest {
        id: "p1".into(),
        statement: "测试命题".into(),
        formula: "gap = f(x)".into(),
        domain: Domain { family: "toy".into(), axes: BTreeMap::new() },
        falsifier: Falsifier { measurement: "gap".into(), threshold: 0.1, direction: "abs_gt".into() },
    })
    .unwrap();
    let counterexample = attack_proposition(AttackRequest {
        proposition: proposition.clone(),
        artifact: "a1".into(),
        artifact_digest: format!("sha256:{}", "a".repeat(64)),
        measurement: Measurement { quantity: "gap".into(), value: 1.05, uncertainty: Some(0.02) },
        expected: 1.0,
        object_axes: Default::default(),
        provenance: Provenance { session: "s1".into(), operation: "proposition.attack".into() },
    })
    .unwrap();
    let mut law = crystallize_law(CrystallizeRequest {
        proposition,
        counterexamples: vec![counterexample],
        transfer: None,
    })
    .unwrap();
    law.authority = AUTHORITY_USER_RATIFIED.into();
    law
}

fn ratify(law: &Law) -> LawRatification {
    ratify_law(RatifyRequest {
        schema: SCHEMA_RATIFY_REQUEST.into(),
        law: law.clone(),
        adjudicator: "用户 A".into(),
        reference: "decision/2026-11-14#12".into(),
        code_version: "test-1".into(),
        provenance: provenance(),
    })
    .unwrap()
}

#[test]
fn ratification_binds_the_law_content_and_self_digest() {
    let law = ratified_law();
    let ratification = ratify(&law);
    assert!(law_ratification_violations(&ratification).is_empty());
    assert!(ratification_matches_law(&ratification, &law).is_empty());
    // 同一内容的规律（重新结晶一份）也匹配：凭证绑定的是规范化内容。
    assert!(ratification_matches_law(&ratification, &ratified_law()).is_empty());
}

#[test]
fn tampered_ratification_is_rejected() {
    let law = ratified_law();
    let mut tampered = ratify(&law);
    tampered.adjudicator = "冒名者".into();
    let violations = law_ratification_violations(&tampered);
    assert!(violations.iter().any(|message| message.contains("自摘要")), "{violations:?}");
}

#[test]
fn ratification_does_not_match_a_drifted_law() {
    let law = ratified_law();
    let ratification = ratify(&law);
    let mut drifted = law.clone();
    drifted.formula = "gap = g(x)".into();
    let violations = ratification_matches_law(&ratification, &drifted);
    assert!(violations.iter().any(|message| message.contains("不是同一内容")), "{violations:?}");

    let violations = ratification_matches_law(&ratification, &ratified_law_named("p2"));
    assert!(violations.iter().any(|message| message.contains("被参照的是")), "{violations:?}");
}

fn ratified_law_named(id: &str) -> Law {
    let proposition = define_proposition(DefineRequest {
        id: id.into(),
        statement: "另一条命题".into(),
        formula: "gap = f(x)".into(),
        domain: Domain { family: "toy".into(), axes: BTreeMap::new() },
        falsifier: Falsifier { measurement: "gap".into(), threshold: 0.1, direction: "abs_gt".into() },
    })
    .unwrap();
    let counterexample = attack_proposition(AttackRequest {
        proposition: proposition.clone(),
        artifact: "a2".into(),
        artifact_digest: format!("sha256:{}", "b".repeat(64)),
        measurement: Measurement { quantity: "gap".into(), value: 1.05, uncertainty: Some(0.02) },
        expected: 1.0,
        object_axes: Default::default(),
        provenance: Provenance { session: "s1".into(), operation: "proposition.attack".into() },
    })
    .unwrap();
    let mut law = crystallize_law(CrystallizeRequest {
        proposition,
        counterexamples: vec![counterexample],
        transfer: None,
    })
    .unwrap();
    law.authority = AUTHORITY_USER_RATIFIED.into();
    law
}

#[test]
fn ratify_refuses_an_unratified_or_incomplete_law() {
    // proposal 阶段的规律：凭证记录的是批准，不代批准。
    let mut proposal_stage = ratified_law();
    proposal_stage.authority = crate::AUTHORITY_PROPOSAL.into();
    let error = ratify_law(RatifyRequest {
        schema: SCHEMA_RATIFY_REQUEST.into(),
        law: proposal_stage,
        adjudicator: "用户 A".into(),
        reference: "decision#1".into(),
        code_version: "test-1".into(),
        provenance: provenance(),
    })
    .unwrap_err();
    assert!(error.reason().contains("不代批准"), "{}", error.reason());
}

#[test]
fn reference_requires_the_ratification_artifact() {
    use crate::contract::Transfer;
    use crate::SCHEMA_TRANSFER;
    let mut law = ratified_law();
    law.transfer = Some(Transfer {
        schema: SCHEMA_TRANSFER.into(),
        anchor: "anchor".into(),
        deviation: 0.2,
        uncertainty: Some(0.05),
    });
    // 无凭证：`user_ratified` 字符串不再单独放行。
    let error = law_reference(ReferenceRequest { law: law.clone(), ratification: None, provenance: provenance() })
        .unwrap_err();
    assert!(matches!(error, crate::PropositionError::Undetermined(_)), "{error:?}");
    assert!(error.reason().contains("缺批准凭证"), "{}", error.reason());

    // 有凭证且与规律对上：放行。
    let ratification = ratify(&law);
    assert!(law_reference(ReferenceRequest {
        law: law.clone(),
        ratification: Some(ratification),
        provenance: provenance(),
    })
    .is_ok());

    // 凭证对不上（另一条规律）：拒绝。
    let other = ratified_law_named("p2");
    let mut other = other;
    other.transfer = law.transfer.clone();
    let mismatched = ratify(&other);
    let error = law_reference(ReferenceRequest {
        law: law.clone(),
        ratification: Some(mismatched),
        provenance: provenance(),
    })
    .unwrap_err();
    assert!(error.reason().contains("不是同一内容"), "{}", error.reason());
}
