use super::*;
use crate::contract::{Falsifier, AUTHORITY_PROPOSAL, AUTHORITY_USER_RATIFIED, SCHEMA_LAW_REFERENCE, SCHEMA_PROPOSITION, STATUS_PROPOSED, DIRECTION_ABS_GT};

fn domain(family: &str, axes: &[(&str, &[&str])]) -> Domain {
    Domain {
        family: family.into(),
        axes: axes
            .iter()
            .map(|(k, v)| (k.to_string(), v.iter().map(|s| s.to_string()).collect()))
            .collect(),
    }
}

fn reference(dom: Domain) -> LawReference {
    LawReference {
        schema: SCHEMA_LAW_REFERENCE.into(),
        law: "law.norm_scale".into(),
        formula: "norm_scale = sqrt(d)".into(),
        domain: dom,
        deviation: 0.01,
        uncertainty: 0.05,
        authority: AUTHORITY_USER_RATIFIED.into(),
        provenance: Provenance { session: "s".into(), operation: "proposition.reference".into() },
    }
}

fn proposition(dom: Domain) -> Proposition {
    Proposition {
        schema: SCHEMA_PROPOSITION.into(),
        id: "prop.norm_scale".into(),
        statement: "norm scales with sqrt(d)".into(),
        formula: "norm_scale = sqrt(d)".into(),
        domain: dom,
        falsifier: Falsifier { measurement: "norm_scale".into(), threshold: 0.1, direction: DIRECTION_ABS_GT.into() },
        status: STATUS_PROPOSED.into(),
        evidence: vec![],
    }
}

fn request(ref_dom: Domain, prop_dom: Domain) -> AcceptReferenceRequest {
    AcceptReferenceRequest {
        reference: reference(ref_dom),
        proposition: proposition(prop_dom),
        provenance: Provenance { session: "s".into(), operation: "proposition.accept_reference".into() },
    }
}

#[test]
fn covering_domain_is_accepted() {
    let wide = domain("dense", &[("norm_kind", &["rmsnorm", "layernorm"])]);
    let narrow = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let acceptance = accept_reference(request(wide, narrow)).expect("accepts");
    assert!(acceptance.accepted);
    assert_eq!(acceptance.uncertainty, 0.05);
    assert!(reference_acceptance_violations(&acceptance).is_empty());
}

#[test]
fn non_covering_domain_is_rejected_no_extrapolation() {
    let narrow = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let wide = domain("dense", &[("norm_kind", &["rmsnorm", "layernorm"])]);
    let acceptance = accept_reference(request(narrow, wide)).expect("produces record");
    assert!(!acceptance.accepted);
    assert!(reference_acceptance_violations(&acceptance).is_empty());
}

#[test]
fn different_family_is_rejected() {
    let dense = domain("dense", &[]);
    let moe = domain("moe", &[]);
    let acceptance = accept_reference(request(dense, moe)).expect("produces record");
    assert!(!acceptance.accepted);
}

#[test]
fn tampered_accepted_flag_is_flagged() {
    let narrow = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let wide = domain("dense", &[("norm_kind", &["rmsnorm", "layernorm"])]);
    let mut acceptance = accept_reference(request(narrow, wide)).expect("produces record");
    acceptance.accepted = true;
    let violations = reference_acceptance_violations(&acceptance);
    assert!(violations.iter().any(|v| v.contains("域覆盖复算")), "{violations:?}");
}

#[test]
fn unratified_reference_is_error() {
    let mut req = request(domain("dense", &[]), domain("dense", &[]));
    req.reference.authority = AUTHORITY_PROPOSAL.into();
    assert!(accept_reference(req).is_err());
}

#[test]
fn acceptance_embeds_domains_for_independent_recompute() {
    let wide = domain("dense", &[("norm_kind", &["rmsnorm", "layernorm"])]);
    let narrow = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let acceptance = accept_reference(request(wide.clone(), narrow.clone())).expect("accepts");
    assert_eq!(acceptance.law_domain, wide);
    assert_eq!(acceptance.proposition_domain, narrow);
    assert_eq!(acceptance.law, "law.norm_scale");
    assert_eq!(acceptance.proposition, "prop.norm_scale");
}