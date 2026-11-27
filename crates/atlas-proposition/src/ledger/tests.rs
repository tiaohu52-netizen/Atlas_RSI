use super::*;
use crate::contract::{Domain, Falsifier, Provenance, Transfer};
use crate::ops::{attack_proposition, crystallize_law, define_proposition, AttackRequest, CrystallizeRequest, DefineRequest};
use crate::ratification::{ratify_law, RatifyRequest, SCHEMA_RATIFY_REQUEST};
use std::collections::BTreeMap;

fn provenance() -> Provenance {
    Provenance { session: "s1".into(), operation: "proposition.attack".into() }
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
        measurement: crate::contract::Measurement { quantity: "gap".into(), value: 1.05, uncertainty: Some(0.02) },
        expected: 1.0,
        object_axes: Default::default(),
        provenance: provenance(),
    })
    .unwrap();
    let mut law = crystallize_law(CrystallizeRequest {
        proposition,
        counterexamples: vec![counterexample],
        transfer: Some(Transfer {
            schema: crate::SCHEMA_TRANSFER.into(),
            anchor: "anchor".into(),
            deviation: 0.2,
            uncertainty: Some(0.05),
        }),
    })
    .unwrap();
    law.authority = crate::AUTHORITY_USER_RATIFIED.into();
    law
}

fn ratify(law: &Law) -> LawRatification {
    ratify_law(RatifyRequest {
        schema: SCHEMA_RATIFY_REQUEST.into(),
        law: law.clone(),
        adjudicator: "用户 A".into(),
        reference: "decision/2026-11-14#12".into(),
        code_version: "test-1".into(),
        provenance: Provenance { session: "s1".into(), operation: "proposition.ratify".into() },
    })
    .unwrap()
}

#[test]
fn ledger_assembles_sorts_and_digests() {
    let law_b = ratified_law_named("pB");
    let law_a = ratified_law_named("pA");
    let ledger = build_ledger(
        vec![
            LawLedgerEntry { law: law_b.clone(), ratification: Some(ratify(&law_b)) },
            LawLedgerEntry { law: law_a.clone(), ratification: None },
        ],
        "test ledger",
    )
    .unwrap();
    assert_eq!(ledger.entries.len(), 2);
    assert_eq!(ledger.entries[0].law.id, "law.pA", "按规律 id 排序");
    assert!(ledger.entries[0].ratification.is_none());
    assert!(law_ledger_violations(&ledger).is_empty());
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
        artifact: format!("a-{id}"),
        artifact_digest: format!("sha256:{}", "b".repeat(64)),
        measurement: crate::contract::Measurement { quantity: "gap".into(), value: 1.05, uncertainty: Some(0.02) },
        expected: 1.0,
        object_axes: Default::default(),
        provenance: provenance(),
    })
    .unwrap();
    let mut law = crystallize_law(CrystallizeRequest {
        proposition,
        counterexamples: vec![counterexample],
        transfer: None,
    })
    .unwrap();
    law.authority = crate::AUTHORITY_USER_RATIFIED.into();
    law
}

#[test]
fn tampered_entry_is_rejected_at_ingest() {
    // 凭证对 law_A、规律是 law_B：ratification_matches_law 必拒（坏条目不洗进台账）。
    let law_a = ratified_law();
    let law_b = ratified_law_named("pB");
    let rat_a = ratify(&law_a);
    let bad = build_ledger(
        vec![LawLedgerEntry { law: law_b.clone(), ratification: Some(rat_a) }],
        "test",
    );
    assert!(bad.is_err(), "凭证与规律不一致的条目不得入库");

    // 凭证与规律一致（drifted 是另一条合法规律，凭证对它重签）⇒ 入库成功。
    let drifted = ratified_law_named("pDrift");
    let drifted_rat = ratify(&drifted);
    let ok = build_ledger(
        vec![LawLedgerEntry { law: drifted, ratification: Some(drifted_rat) }],
        "test",
    );
    assert!(ok.is_ok(), "{}", ok.unwrap_err().reason());
}

#[test]
fn tampered_ledger_digest_is_flagged() {
    let law = ratified_law();
    let mut ledger = build_ledger(
        vec![LawLedgerEntry { law, ratification: None }],
        "test",
    )
    .unwrap();
    ledger.entries.push(LawLedgerEntry { law: ratified_law_named("pZ"), ratification: None });
    // 追加条目后没重算摘要 ⇒ 违例核必红。
    assert!(law_ledger_violations(&ledger)
        .iter()
        .any(|message| message.contains("摘要与内容不一致")));
}

#[test]
fn ratification_lookup_retrieves_the_stored_voucher() {
    let law = ratified_law();
    let ratification = ratify(&law);
    let ledger = build_ledger(
        vec![LawLedgerEntry { law: law.clone(), ratification: Some(ratification) }],
        "test",
    )
    .unwrap();
    // 检索：按规律 id 取凭证——law_reference 的批准检查可以消费这个而不是调用方即席供给。
    let entry = ratification_of(&ledger, "law.p1").expect("已入库规律必须能检索到");
    assert!(ratification_matches_law(entry.ratification.as_ref().unwrap(), &law).is_empty());
    assert!(ratification_of(&ledger, "law.absent").is_none());
}

#[test]
fn duplicate_ingest_is_refused() {
    let law = ratified_law();
    let error = build_ledger(
        vec![
            LawLedgerEntry { law: law.clone(), ratification: None },
            LawLedgerEntry { law, ratification: None },
        ],
        "test",
    )
    .unwrap_err();
    assert!(error.reason().contains("重复入库"), "{}", error.reason());
}
