use super::*;

fn passing_row(quantity: &str) -> SubstitutionRow {
    SubstitutionRow {
        quantity: quantity.into(),
        location: "layer0.head0".into(),
        truth_ref: Some("fixtures/truth.json#/rows/0".into()),
        tolerance_source: Some("spec#/meta/tolerances/zero_abs".into()),
        axis: Some("norm_kind".into()),
        axis_realized: Some(true),
        anchor_measured: Some(1.0),
        anchor_expected: Some(1.0),
        anchor_tolerance: Some(0.125),
        domain: Some("d_model<=64".into()),
        in_domain: true,
        verdict: STATUS_RECOVERED.into(),
        provenance: "measurement:session#artifacts/head0".into(),
    }
}

fn request(rows: Vec<SubstitutionRow>) -> SubstitutionRequest {
    SubstitutionRequest {
        generator: "foundry.substitute".into(),
        generator_version: "1".into(),
        spec_digest: "sha256:spec".into(),
        anchor_digest: "sha256:anchor".into(),
        rows,
    }
}

fn certificate(rows: Vec<SubstitutionRow>) -> SubstitutionCertificate {
    certify_substitution(&request(rows)).expect("certificate produces")
}

#[test]
fn all_four_criteria_pass_is_recovered() {
    let cert = certificate(vec![passing_row("head0_output_norm")]);
    assert_eq!(cert.rows[0].verdict, STATUS_RECOVERED);
    assert_eq!(cert.counts.recovered, 1);
    assert!(substitution_violations(&cert).is_empty());
}

#[test]
fn out_of_domain_is_undetermined_not_extrapolated() {
    let mut row = passing_row("head0_output_norm");
    row.in_domain = false;
    let cert = certificate(vec![row]);
    assert_eq!(cert.rows[0].verdict, STATUS_UNDETERMINED);
    assert!(substitution_violations(&cert).is_empty());
}

#[test]
fn missing_anchor_measurement_is_undetermined() {
    let mut row = passing_row("head0_output_norm");
    row.anchor_measured = None;
    let cert = certificate(vec![row]);
    assert_eq!(cert.rows[0].verdict, STATUS_UNDETERMINED);
}

#[test]
fn missing_domain_declaration_is_undetermined() {
    let mut row = passing_row("head0_output_norm");
    row.domain = None;
    let cert = certificate(vec![row]);
    assert_eq!(cert.rows[0].verdict, STATUS_UNDETERMINED);
}

#[test]
fn anchor_out_of_tolerance_is_refuted() {
    let mut row = passing_row("head0_output_norm");
    row.anchor_measured = Some(2.0);
    let cert = certificate(vec![row]);
    assert_eq!(cert.rows[0].verdict, STATUS_REFUTED);
}

#[test]
fn unrealized_axis_is_refuted() {
    let mut row = passing_row("head0_output_norm");
    row.axis_realized = Some(false);
    let cert = certificate(vec![row]);
    assert_eq!(cert.rows[0].verdict, STATUS_REFUTED);
}

#[test]
fn truth_without_independent_tolerance_source_is_refuted() {
    let mut row = passing_row("head0_output_norm");
    row.tolerance_source = None;
    let cert = certificate(vec![row]);
    assert_eq!(cert.rows[0].verdict, STATUS_REFUTED);
}

#[test]
fn producer_overwrites_declared_verdict() {
    let mut row = passing_row("head0_output_norm");
    row.in_domain = false;
    row.verdict = STATUS_RECOVERED.into();
    let cert = certificate(vec![row]);
    assert_eq!(cert.rows[0].verdict, STATUS_UNDETERMINED);
}

#[test]
fn tampered_verdict_is_flagged() {
    let mut cert = certificate(vec![passing_row("head0_output_norm")]);
    cert.rows[0].verdict = STATUS_UNDETERMINED.into();
    let violations = substitution_violations(&cert);
    assert!(violations.iter().any(|v| v.contains("判据复算")), "{violations:?}");
}

#[test]
fn tampered_counts_are_flagged() {
    let mut cert = certificate(vec![passing_row("head0_output_norm")]);
    cert.counts.recovered = 0;
    let violations = substitution_violations(&cert);
    assert!(violations.iter().any(|v| v.contains("counts 与逐行重算不一致")), "{violations:?}");
}

#[test]
fn duplicate_quantity_is_flagged() {
    let mut cert = certificate(vec![passing_row("head0_output_norm")]);
    cert.rows.push(cert.rows[0].clone());
    cert.counts = substitution_counts(&cert.rows);
    let violations = substitution_violations(&cert);
    assert!(violations.iter().any(|v| v.contains("量重复")), "{violations:?}");
}

#[test]
fn empty_rows_is_error() {
    assert!(certify_substitution(&request(vec![])).is_err());
}

#[test]
fn empty_spec_digest_is_error() {
    let mut req = request(vec![passing_row("head0_output_norm")]);
    req.spec_digest = " ".into();
    assert!(certify_substitution(&req).is_err());
}

#[test]
fn counts_partition_all_rows() {
    let mut a = passing_row("a");
    a.in_domain = false;
    let mut b = passing_row("b");
    b.anchor_measured = Some(9.0);
    let cert = certificate(vec![passing_row("c"), a, b]);
    assert_eq!(cert.counts.rows, 3);
    assert_eq!(cert.counts.recovered, 1);
    assert_eq!(cert.counts.refuted, 1);
    assert_eq!(cert.counts.undetermined, 1);
    assert!(substitution_violations(&cert).is_empty());
}