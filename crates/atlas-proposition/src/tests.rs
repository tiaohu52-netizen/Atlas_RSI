use crate::*;
use std::collections::BTreeMap;

fn falsifier(direction: &str, threshold: f64) -> Falsifier {
    Falsifier { measurement: "gap".into(), threshold, direction: direction.into() }
}

fn proposition(direction: &str, threshold: f64) -> Proposition {
    define_proposition(DefineRequest {
        id: "p1".into(),
        statement: "测试命题".into(),
        formula: "gap = f(x)".into(),
        domain: Domain { family: "toy".into(), axes: BTreeMap::new() },
        falsifier: falsifier(direction, threshold),
    })
    .unwrap()
}

fn measurement(value: f64, uncertainty: Option<f64>) -> Measurement {
    Measurement { quantity: "gap".into(), value, uncertainty }
}

fn provenance() -> Provenance {
    Provenance { session: "s1".into(), operation: "proposition.attack".into() }
}

fn attack(p: &Proposition, value: f64, u: Option<f64>, expected: f64, artifact: &str) -> Counterexample {
    attack_proposition(AttackRequest {
        proposition: p.clone(),
        artifact: artifact.into(),
        artifact_digest: "sha256:abc".into(),
        measurement: measurement(value, u),
        expected,
        object_axes: Default::default(),
        provenance: provenance(),
    })
    .unwrap()
}

#[test]
fn abs_gt_interval_propagation() {
    let f = falsifier("abs_gt", 0.1);
    assert_eq!(recompute_verdict(&f, &measurement(1.5, Some(0.05)), 1.0), VERDICT_REFUTED);
    assert_eq!(recompute_verdict(&f, &measurement(1.05, Some(0.02)), 1.0), VERDICT_SURVIVED);
    assert_eq!(recompute_verdict(&f, &measurement(1.1, Some(0.05)), 1.0), VERDICT_UNDETERMINED);
    // 边界：|d| 恰等于阈值（用二进制可精确表示的 0.125）⇒ 谓词 `> threshold` 稳健为假 ⇒ 幸存。
    let edge = falsifier("abs_gt", 0.125);
    assert_eq!(recompute_verdict(&edge, &measurement(1.125, Some(0.0)), 1.0), VERDICT_SURVIVED);
}

#[test]
fn abs_lt_interval_propagation() {
    let f = falsifier("abs_lt", 0.1);
    assert_eq!(recompute_verdict(&f, &measurement(1.05, Some(0.02)), 1.0), VERDICT_REFUTED);
    assert_eq!(recompute_verdict(&f, &measurement(1.5, Some(0.05)), 1.0), VERDICT_SURVIVED);
    assert_eq!(recompute_verdict(&f, &measurement(1.1, Some(0.05)), 1.0), VERDICT_UNDETERMINED);
    let edge = falsifier("abs_lt", 0.125);
    assert_eq!(recompute_verdict(&edge, &measurement(1.125, Some(0.0)), 1.0), VERDICT_SURVIVED);
}

#[test]
fn gt_interval_propagation() {
    let f = falsifier("gt", 0.1);
    assert_eq!(recompute_verdict(&f, &measurement(1.5, Some(0.05)), 1.0), VERDICT_REFUTED);
    assert_eq!(recompute_verdict(&f, &measurement(1.05, Some(0.02)), 1.0), VERDICT_SURVIVED);
    assert_eq!(recompute_verdict(&f, &measurement(1.1, Some(0.05)), 1.0), VERDICT_UNDETERMINED);
}

#[test]
fn lt_interval_propagation() {
    let f = falsifier("lt", 0.1);
    assert_eq!(recompute_verdict(&f, &measurement(0.5, Some(0.05)), 1.0), VERDICT_REFUTED);
    assert_eq!(recompute_verdict(&f, &measurement(1.5, Some(0.05)), 1.0), VERDICT_SURVIVED);
    assert_eq!(recompute_verdict(&f, &measurement(1.1, Some(0.05)), 1.0), VERDICT_UNDETERMINED);
}

#[test]
fn missing_or_invalid_uncertainty_is_undetermined() {
    let f = falsifier("abs_gt", 0.1);
    assert_eq!(recompute_verdict(&f, &measurement(1.5, None), 1.0), VERDICT_UNDETERMINED);
    assert_eq!(recompute_verdict(&f, &measurement(1.5, Some(f64::NAN)), 1.0), VERDICT_UNDETERMINED);
    assert_eq!(recompute_verdict(&f, &measurement(1.5, Some(-0.1)), 1.0), VERDICT_UNDETERMINED);
    assert_eq!(recompute_verdict(&f, &measurement(f64::NAN, Some(0.1)), 1.0), VERDICT_UNDETERMINED);
}

#[test]
fn interval_straddling_zero_uses_min_abs_zero() {
    // d ∈ [-0.2, 0.2] 跨 0 ⇒ min|d| = 0，abs_gt 不能稳健证伪。
    let f = falsifier("abs_gt", 0.1);
    assert_eq!(recompute_verdict(&f, &measurement(1.0, Some(0.2)), 1.0), VERDICT_UNDETERMINED);
}

#[test]
fn define_normalizes_domain_axes() {
    let mut axes = BTreeMap::new();
    axes.insert("depth".to_string(), vec!["4".into(), "2".into(), "4".into()]);
    let p = define_proposition(DefineRequest {
        id: "p".into(),
        statement: "s".into(),
        formula: "f".into(),
        domain: Domain { family: "toy".into(), axes },
        falsifier: falsifier("abs_gt", 0.1),
    })
    .unwrap();
    assert_eq!(p.status, STATUS_PROPOSED);
    assert_eq!(p.domain.axes["depth"], vec!["2".to_string(), "4".to_string()]);
    assert!(proposition_violations(&p).is_empty());
}

#[test]
fn define_rejects_bad_falsifier() {
    let err = define_proposition(DefineRequest {
        id: "p".into(),
        statement: "s".into(),
        formula: "f".into(),
        domain: Domain { family: "toy".into(), axes: BTreeMap::new() },
        falsifier: falsifier("sideways", 0.1),
    })
    .unwrap_err();
    assert_eq!(err.code(), "invalid_input");
}

#[test]
fn attack_rejects_quantity_mismatch() {
    let p = proposition("abs_gt", 0.1);
    let err = attack_proposition(AttackRequest {
        proposition: p,
        artifact: "a".into(),
        artifact_digest: "sha256:abc".into(),
        measurement: Measurement { quantity: "other".into(), value: 1.5, uncertainty: Some(0.05) },
        expected: 1.0,
        object_axes: Default::default(),
        provenance: provenance(),
    })
    .unwrap_err();
    assert_eq!(err.code(), "invalid_input");
}

#[test]
fn attack_produces_undetermined_record_without_bound() {
    let p = proposition("abs_gt", 0.1);
    let c = attack(&p, 1.5, None, 1.0, "a");
    assert_eq!(c.verdict, VERDICT_UNDETERMINED);
    assert!(counterexample_violations(&c).is_empty());
}

#[test]
fn counterexample_verdict_must_be_recomputable() {
    let p = proposition("abs_gt", 0.1);
    let mut c = attack(&p, 1.5, Some(0.05), 1.0, "a");
    assert_eq!(c.verdict, VERDICT_REFUTED);
    // 篡改判定为 survived：复算不变量必须抓住它（这条断言能变红）。
    c.verdict = VERDICT_SURVIVED.into();
    let violations = counterexample_violations(&c);
    assert!(violations.iter().any(|v| v.contains("复算")), "{violations:?}");
}

#[test]
fn transfer_deviation_is_absolute_difference() {
    let t = transfer_law(TransferRequest {
        anchor: "anchor".into(),
        predicted: 2.0,
        measured: 2.3,
        uncertainty: Some(0.05),
    })
    .unwrap();
    assert!((t.deviation - 0.3).abs() < 1e-12);
    let t2 = transfer_law(TransferRequest {
        anchor: "anchor".into(),
        predicted: 2.3,
        measured: 2.0,
        uncertainty: None,
    })
    .unwrap();
    assert!((t2.deviation - 0.3).abs() < 1e-12);
    assert!(t2.uncertainty.is_none());
}

#[test]
fn crystallize_supported_when_no_refutation() {
    let p = proposition("abs_gt", 0.1);
    let c1 = attack(&p, 1.05, Some(0.02), 1.0, "a1");
    let c2 = attack(&p, 1.03, Some(0.02), 1.0, "a2");
    let law = crystallize_law(CrystallizeRequest {
        proposition: p,
        counterexamples: vec![c1, c2],
        transfer: None,
    })
    .unwrap();
    assert_eq!(law.status, STATUS_SUPPORTED);
    assert_eq!(law.authority, AUTHORITY_PROPOSAL);
    assert_eq!(law.support.len(), 2);
    assert!(law.counterexamples.is_empty());
    assert!(law_violations(&law).is_empty());
}

#[test]
fn law_sound_recomputes_support_records() {
    let p = proposition("abs_gt", 0.1);
    let c = attack(&p, 1.05, Some(0.02), 1.0, "a1");
    let mut law = crystallize_law(CrystallizeRequest {
        proposition: p,
        counterexamples: vec![c],
        transfer: None,
    })
    .unwrap();
    assert_eq!(law.support_records.len(), 1);
    assert!(law_sound_violations(&law).is_empty(), "{law:?}");

    // 记录里的 verdict 是声明，不是证据：改成 refuted 必须被现场复算抓住。
    law.support_records[0].verdict = VERDICT_REFUTED.into();
    let violations = law_sound_violations(&law);
    assert!(
        violations.iter().any(|v| v.contains("复算") || v.contains("不是 survived")),
        "{violations:?}"
    );
    // `law.sound` 用的是完整核：非空但被篡改的记录同样必须被拒，不能只看形状。
    assert!(
        !law_complete_violations(&law).is_empty(),
        "篡改的支撑记录逃过了 law_complete_violations"
    );

    // 旧 `/1` 规律只有字符串 id：可以读，但不能声明 sound。
    let mut legacy = law.clone();
    legacy.support_records.clear();
    let violations = law_sound_violations(&legacy);
    assert!(violations.iter().any(|v| v.contains("support_records 缺失")), "{violations:?}");
}

#[test]
fn crystallize_domain_restricted_when_refuted() {
    let p = proposition("abs_gt", 0.1);
    let survived = attack(&p, 1.05, Some(0.02), 1.0, "a1");
    let refuted = attack(&p, 1.5, Some(0.05), 1.0, "a2");
    let undetermined = attack(&p, 1.1, Some(0.05), 1.0, "a3");
    let law = crystallize_law(CrystallizeRequest {
        proposition: p,
        counterexamples: vec![survived, refuted, undetermined],
        transfer: None,
    })
    .unwrap();
    assert_eq!(law.status, STATUS_DOMAIN_RESTRICTED);
    assert_eq!(law.support.len(), 1);
    assert_eq!(law.counterexamples.len(), 1);
    assert!(law_violations(&law).is_empty());
}

#[test]
fn crystallize_without_support_is_undetermined() {
    let p = proposition("abs_gt", 0.1);
    let refuted = attack(&p, 1.5, Some(0.05), 1.0, "a1");
    let err = crystallize_law(CrystallizeRequest {
        proposition: p,
        counterexamples: vec![refuted],
        transfer: None,
    })
    .unwrap_err();
    assert_eq!(err.code(), "undetermined");
}

#[test]
fn crystallize_rejects_foreign_counterexample() {
    let p = proposition("abs_gt", 0.1);
    let mut c = attack(&p, 1.05, Some(0.02), 1.0, "a1");
    c.proposition = "other".into();
    let err = crystallize_law(CrystallizeRequest {
        proposition: p,
        counterexamples: vec![c],
        transfer: None,
    })
    .unwrap_err();
    assert_eq!(err.code(), "invalid_input");
}

/// 把 refuted 手改成 survived：复算仍为 refuted ⇒ 不得被计为支撑。
#[test]
fn crystallize_rejects_declared_survived_without_recomputation() {
    let p = proposition("abs_gt", 0.1);
    let mut forged = attack(&p, 1.5, Some(0.05), 1.0, "a2");
    assert_eq!(forged.verdict, VERDICT_REFUTED);
    forged.verdict = VERDICT_SURVIVED.into();
    let err = crystallize_law(CrystallizeRequest {
        proposition: p,
        counterexamples: vec![forged],
        transfer: None,
    })
    .unwrap_err();
    assert_eq!(err.code(), "invalid_input");
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("复算")),
        "{err:?}"
    );
}

/// 换一套判据仍能自洽判 refuted，但它不是这条命题的判据：不得计为同一支撑。
#[test]
fn crystallize_rejects_a_counterexample_with_a_foreign_falsifier() {
    let p = proposition("abs_gt", 0.1);
    let mut foreign = attack(&p, 1.5, Some(0.05), 1.0, "a2");
    foreign.falsifier.threshold = 0.4;
    foreign.measurement.value = 2.0;
    foreign.measurement.uncertainty = Some(0.01);
    assert_eq!(
        recompute_verdict(&foreign.falsifier, &foreign.measurement, foreign.expected),
        VERDICT_REFUTED
    );
    let err = crystallize_law(CrystallizeRequest {
        proposition: proposition("abs_gt", 0.1),
        counterexamples: vec![foreign],
        transfer: None,
    })
    .unwrap_err();
    assert_eq!(err.code(), "invalid_input");
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("falsifier")),
        "{err:?}"
    );
}

/// 同一 `命题@对象` 重复出现只计一次；同名不同摘要 / 两种判定 / 不同公式必须拒绝。
#[test]
fn crystallize_deduplicates_one_support_and_rejects_two_digests() {    let p = proposition("abs_gt", 0.1);
    let c1 = attack(&p, 1.05, Some(0.02), 1.0, "a1");
    let c2 = attack(&p, 1.05, Some(0.02), 1.0, "a1");
    let law = crystallize_law(CrystallizeRequest {
        proposition: p,
        counterexamples: vec![c1.clone(), c2.clone()],
        transfer: None,
    })
    .unwrap();
    assert_eq!(law.support.len(), 1);

    let p2 = proposition("abs_gt", 0.1);
    let mut forged = c2;
    forged.artifact_digest = "sha256:another".into();
    let err = crystallize_law(CrystallizeRequest {
        proposition: p2,
        counterexamples: vec![c1, forged],
        transfer: None,
    })
    .unwrap_err();
    assert_eq!(err.code(), "invalid_input");
}

/// 同一 `命题@对象` 但公式不同：同 ID 不证明同一，不能计为同一支撑。
#[test]
fn crystallize_rejects_same_id_with_a_different_formula() {
    let p = proposition("abs_gt", 0.1);
    let c1 = attack(&p, 1.05, Some(0.02), 1.0, "a1");
    let mut c2 = attack(&p, 1.05, Some(0.02), 1.0, "a1");
    c2.proposition_formula = "gap = g(x)".into();
    let err = crystallize_law(CrystallizeRequest {
        proposition: p,
        counterexamples: vec![c1, c2],
        transfer: None,
    })
    .unwrap_err();
    assert_eq!(err.code(), "invalid_input");
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("公式")),
        "{err:?}"
    );
}

fn ratified_law(with_transfer: bool, with_bound: bool) -> Law {
    let p = proposition("abs_gt", 0.1);
    let c = attack(&p, 1.05, Some(0.02), 1.0, "a1");
    let transfer = if with_transfer {
        Some(Transfer {
            schema: SCHEMA_TRANSFER.into(),
            anchor: "anchor".into(),
            deviation: 0.2,
            uncertainty: if with_bound { Some(0.05) } else { None },
        })
    } else {
        None
    };
    let mut law = crystallize_law(CrystallizeRequest {
        proposition: p,
        counterexamples: vec![c],
        transfer,
    })
    .unwrap();
    law.authority = AUTHORITY_USER_RATIFIED.into();
    law
}

#[test]
fn reference_requires_ratification() {
    let p = proposition("abs_gt", 0.1);
    let c = attack(&p, 1.05, Some(0.02), 1.0, "a1");
    let law = crystallize_law(CrystallizeRequest {
        proposition: p,
        counterexamples: vec![c],
        transfer: Some(Transfer { schema: SCHEMA_TRANSFER.into(), anchor: "anchor".into(), deviation: 0.2, uncertainty: Some(0.05) }),
    })
    .unwrap();
    let err = law_reference(ReferenceRequest { law, ratification: None, provenance: provenance() }).unwrap_err();
    assert_eq!(err.code(), "undetermined");
}

#[test]
fn reference_requires_transfer_and_bound() {
    let err = law_reference(ReferenceRequest {
        law: ratified_law(false, false),
        ratification: None,
        provenance: provenance(),
    })
    .unwrap_err();
    assert_eq!(err.code(), "undetermined");
    let err = law_reference(ReferenceRequest {
        law: ratified_law(true, false),
        ratification: None,
        provenance: provenance(),
    })
    .unwrap_err();
    assert_eq!(err.code(), "undetermined");
}

fn ratify(law: &Law) -> crate::ratification::LawRatification {
    crate::ratification::ratify_law(crate::ratification::RatifyRequest {
        schema: crate::ratification::SCHEMA_RATIFY_REQUEST.into(),
        law: law.clone(),
        adjudicator: "用户 A".into(),
        reference: "decision/2026-11-14#12".into(),
        code_version: "test-1".into(),
        provenance: provenance(),
    })
    .unwrap()
}

#[test]
fn reference_succeeds_when_ratified_with_bound() {
    let law = ratified_law(true, true);
    let r = law_reference(ReferenceRequest {
        ratification: Some(ratify(&law)),
        law,
        provenance: provenance(),
    })
    .unwrap();
    assert_eq!(r.authority, AUTHORITY_USER_RATIFIED);
    assert!((r.deviation - 0.2).abs() < 1e-12);
    assert!((r.uncertainty - 0.05).abs() < 1e-12);
    assert!(law_reference_violations(&r).is_empty());
}

#[test]
fn ratified_law_without_transfer_is_valid_but_not_referenceable() {
    let law = ratified_law(false, false);
    // 批准本身不要求迁移：这是一份合法规律，只是还不能成为参照。
    assert!(law_violations(&law).is_empty());
    let err = law_reference(ReferenceRequest { law, ratification: None, provenance: provenance() }).unwrap_err();
    assert_eq!(err.code(), "undetermined");
}
