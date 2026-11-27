use super::*;
use crate::contract::{
    Domain, Falsifier, Measurement, AUTHORITY_USER_RATIFIED, DIRECTION_ABS_GT, SCHEMA_COUNTEREXAMPLE,
    SCHEMA_LAW, SCHEMA_PROPOSITION, STATUS_PROPOSED, STATUS_SUPPORTED, VERDICT_SURVIVED,
    VERDICT_UNDETERMINED,
};
use crate::ops::PropositionError;

const FORMULA: &str = "norm_scale = sqrt(d)";

fn domain(family: &str, axes: &[(&str, &[&str])]) -> Domain {
    Domain {
        family: family.into(),
        axes: axes
            .iter()
            .map(|(k, v)| (k.to_string(), v.iter().map(|s| s.to_string()).collect()))
            .collect(),
    }
}

fn proposition(dom: Domain) -> Proposition {
    Proposition {
        schema: SCHEMA_PROPOSITION.into(),
        id: "prop.norm_scale".into(),
        statement: "norm scales with sqrt(d)".into(),
        formula: FORMULA.into(),
        domain: dom,
        falsifier: Falsifier {
            measurement: "norm_scale".into(),
            threshold: 0.1,
            direction: DIRECTION_ABS_GT.into(),
        },
        status: STATUS_PROPOSED.into(),
        evidence: vec![],
    }
}

fn law(id: &str, formula: &str, dom: Domain) -> Law {
    Law {
        schema: SCHEMA_LAW.into(),
        id: id.into(),
        formula: formula.into(),
        domain: dom,
        support: vec![format!("prop.norm_scale@anchor_{id}")],
        support_records: Vec::new(),        counterexamples: vec![],
        transfer: None,
        status: STATUS_SUPPORTED.into(),
        authority: AUTHORITY_PROPOSAL.into(),
    }
}

fn counterexample(verdict: &str) -> Counterexample {
    let (value, uncertainty) = match verdict {
        VERDICT_REFUTED => (2.0, Some(0.01)),
        VERDICT_SURVIVED => (1.0, Some(0.01)),
        _ => (2.0, None),
    };
    Counterexample {
        schema: SCHEMA_COUNTEREXAMPLE.into(),
        proposition: "prop.norm_scale".into(),
        proposition_formula: "norm_scale = sqrt(d)".into(),
        artifact: "obj.attack".into(),
        artifact_digest: format!("sha256:{}", "a".repeat(64)),
        falsifier: Falsifier {
            measurement: "norm_scale".into(),
            threshold: 0.1,
            direction: DIRECTION_ABS_GT.into(),
        },
        measurement: Measurement {
            quantity: "norm_scale".into(),
            value,
            uncertainty,
        },
        expected: 1.0,
        object_axes: Default::default(),
        verdict: verdict.into(),
        provenance: Provenance { session: "s".into(), operation: "proposition.attack".into() },
    }
}

fn budget() -> BudgetDecl {
    BudgetDecl { max_worlds: 1024, max_subsets: 1024 }
}

fn request(laws: Vec<Law>, verdict: &str) -> ProposeRevisionRequest {
    ProposeRevisionRequest {
        counterexample: counterexample(verdict),
        proposition: proposition(domain("dense", &[("norm_kind", &["rmsnorm"])])),
        laws,
        budget: budget(),
        provenance: Provenance { session: "s".into(), operation: "proposition.propose_revision".into() },
    }
}

#[test]
fn refuted_counterexample_retracts_covering_law() {
    let dom = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let revision = propose_revision(request(vec![law("law.p", FORMULA, dom)], VERDICT_REFUTED))
        .expect("produces proposal");
    assert_eq!(revision.implicated, vec!["law.p"]);
    assert_eq!(revision.retracted, vec!["law.p"]);
    assert!(revision.kept.is_empty());
    assert!(revision.consistent);
    assert_eq!(revision.authority, AUTHORITY_PROPOSAL);
    assert_eq!(revision.criterion, CRITERION_TIER_LEXIMAX);
    assert!(law_revision_violations(&revision).is_empty());
}

#[test]
fn revision_rejects_same_id_with_a_different_formula() {
    let dom = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let mut req = request(vec![law("law.p", FORMULA, dom)], VERDICT_REFUTED);
    req.counterexample.proposition_formula = "norm_scale = d".into();
    let err = propose_revision(req).unwrap_err();
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("公式")),
        "{err:?}"
    );
}

#[test]
fn wider_law_covering_domain_is_also_implicated() {
    let wide = domain("dense", &[("norm_kind", &["rmsnorm", "layernorm"])]);
    let revision = propose_revision(request(vec![law("law.wide", FORMULA, wide)], VERDICT_REFUTED))
        .expect("produces proposal");
    assert_eq!(revision.retracted, vec!["law.wide"]);
    assert!(law_revision_violations(&revision).is_empty());
}

#[test]
fn narrower_law_not_covering_is_kept() {
    // 规律域 ⊂ 命题域：不覆盖被证伪命题域 ⇒ 不牵连（域外不外推）。
    let narrow = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let prop_wide = domain("dense", &[("norm_kind", &["rmsnorm", "layernorm"])]);
    let mut req = request(vec![law("law.narrow", FORMULA, narrow)], VERDICT_REFUTED);
    req.proposition = proposition(prop_wide);
    let revision = propose_revision(req).expect("produces proposal");
    assert!(revision.implicated.is_empty());
    assert!(revision.retracted.is_empty());
    assert_eq!(revision.kept, vec!["law.narrow"]);
    assert!(law_revision_violations(&revision).is_empty());
}

#[test]
fn different_formula_law_is_kept() {
    let dom = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let revision = propose_revision(
        request(vec![law("law.other", "entropy = log(v)", dom)], VERDICT_REFUTED),
    )
    .expect("produces proposal");
    assert!(revision.implicated.is_empty());
    assert_eq!(revision.kept, vec!["law.other"]);
}

#[test]
fn different_family_law_is_kept() {
    let moe = domain("moe", &[("norm_kind", &["rmsnorm"])]);
    let revision = propose_revision(request(vec![law("law.moe", FORMULA, moe)], VERDICT_REFUTED))
        .expect("produces proposal");
    assert!(revision.implicated.is_empty());
    assert_eq!(revision.kept, vec!["law.moe"]);
}

#[test]
fn multiple_implicated_laws_minimal_retraction() {
    let dom = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let laws = vec![
        law("law.a", FORMULA, dom.clone()),
        law("law.b", FORMULA, dom.clone()),
        law("law.c", "entropy = log(v)", dom),
    ];
    let revision = propose_revision(request(laws, VERDICT_REFUTED)).expect("produces proposal");
    assert_eq!(revision.implicated, vec!["law.a", "law.b"]);
    assert_eq!(revision.retracted, vec!["law.a", "law.b"]);
    assert_eq!(revision.kept, vec!["law.c"]);
    assert!(law_revision_violations(&revision).is_empty());
}

#[test]
fn survived_counterexample_yields_undetermined() {
    let dom = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let error = propose_revision(request(vec![law("law.p", FORMULA, dom)], VERDICT_SURVIVED))
        .expect_err("survived does not trigger revision");
    assert!(matches!(error, PropositionError::Undetermined(_)), "{error:?}");
}

#[test]
fn undetermined_counterexample_yields_undetermined() {
    let dom = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let error = propose_revision(request(vec![law("law.p", FORMULA, dom)], VERDICT_UNDETERMINED))
        .expect_err("undetermined does not trigger revision");
    assert!(matches!(error, PropositionError::Undetermined(_)), "{error:?}");
}

#[test]
fn empty_ledger_retracts_nothing() {
    let revision = propose_revision(request(vec![], VERDICT_REFUTED)).expect("produces proposal");
    assert!(revision.implicated.is_empty());
    assert!(revision.retracted.is_empty());
    assert!(revision.kept.is_empty());
    assert!(revision.consistent);
    assert!(law_revision_violations(&revision).is_empty());
}

#[test]
fn no_implicated_law_keeps_all() {
    let dom = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let revision = propose_revision(
        request(vec![law("law.other", "entropy = log(v)", dom)], VERDICT_REFUTED),
    )
    .expect("produces proposal");
    assert!(revision.retracted.is_empty());
    assert_eq!(revision.kept, vec!["law.other"]);
    assert!(revision.consistent);
}

#[test]
fn budget_exceeded_is_needs_backend() {
    let dom = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let mut req = request(vec![law("law.a", FORMULA, dom.clone()), law("law.b", FORMULA, dom)], VERDICT_REFUTED);
    req.budget = BudgetDecl { max_worlds: 1024, max_subsets: 1 };
    let error = propose_revision(req).expect_err("2 laws ⇒ 4 subsets > budget 1");
    assert!(matches!(error, PropositionError::NeedsBackend(_)), "{error:?}");
}

#[test]
fn mismatched_counterexample_proposition_is_error() {
    let dom = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let mut req = request(vec![law("law.p", FORMULA, dom)], VERDICT_REFUTED);
    req.counterexample.proposition = "prop.other".into();
    assert!(propose_revision(req).is_err());
}

#[test]
fn tampered_retracted_is_flagged() {
    let dom = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let mut revision = propose_revision(request(vec![law("law.p", FORMULA, dom)], VERDICT_REFUTED))
        .expect("produces proposal");
    revision.retracted = vec![];
    let violations = law_revision_violations(&revision);
    assert!(violations.iter().any(|v| v.contains("最大一致子集复算")), "{violations:?}");
}

#[test]
fn tampered_implicated_is_flagged() {
    let dom = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let mut revision = propose_revision(request(vec![law("law.p", FORMULA, dom)], VERDICT_REFUTED))
        .expect("produces proposal");
    revision.implicated = vec![];
    let violations = law_revision_violations(&revision);
    assert!(violations.iter().any(|v| v.contains("域覆盖")), "{violations:?}");
}

#[test]
fn tampered_authority_is_flagged() {
    let dom = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let mut revision = propose_revision(request(vec![law("law.p", FORMULA, dom)], VERDICT_REFUTED))
        .expect("produces proposal");
    revision.authority = AUTHORITY_USER_RATIFIED.into();
    let violations = law_revision_violations(&revision);
    assert!(violations.iter().any(|v| v.contains("动作半环")), "{violations:?}");
}

#[test]
fn proposal_embeds_inputs_for_independent_recompute() {
    let dom = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let revision = propose_revision(request(vec![law("law.p", FORMULA, dom.clone())], VERDICT_REFUTED))
        .expect("produces proposal");
    assert_eq!(revision.proposition.id, "prop.norm_scale");
    assert_eq!(revision.counterexample.verdict, VERDICT_REFUTED);
    assert_eq!(revision.laws.len(), 1);
    assert_eq!(revision.laws[0].domain, dom);
    assert_eq!(revision.budget, budget());
}