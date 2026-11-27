use super::*;

fn case(id: &str, kind: &str, verdict: &str) -> CalibrationCase {
    CalibrationCase {
        case_id: id.into(),
        kind: kind.into(),
        judge_verdict: verdict.into(),
        rule_family: "proposition".into(),
        evidence: format!("sealed/{id}.json"),
    }
}

fn request(cases: Vec<CalibrationCase>) -> CalibrationRequest {
    CalibrationRequest {
        code_version: "build-1".into(),
        z: 1.96,
        sealed_set_digest: format!("sha256:{}", "a".repeat(64)),
        generator: "foundry_calibrate.py".into(),
        generator_version: "1".into(),
        cases,
    }
}

#[test]
fn wilson_zero_samples_is_zero() {
    assert_eq!(wilson_interval(0, 0, 1.96), (0.0, 0.0, 0.0));
}

#[test]
fn wilson_zero_successes_has_upper_bound() {
    let (rate, low, high) = wilson_interval(0, 10, 1.96);
    assert_eq!(rate, 0.0);
    assert_eq!(low, 0.0);
    assert!(high > 0.2 && high < 0.3, "high={high}");
}

#[test]
fn wilson_all_successes_has_lower_bound() {
    let (rate, low, high) = wilson_interval(10, 10, 1.96);
    assert_eq!(rate, 1.0);
    assert_eq!(high, 1.0);
    assert!(low > 0.7 && low < 1.0, "low={low}");
}

#[test]
fn wilson_interval_brackets_point_estimate() {
    let (rate, low, high) = wilson_interval(5, 20, 1.96);
    assert_eq!(rate, 0.25);
    assert!(low <= rate && rate <= high);
    assert!(low >= 0.0 && high <= 1.0);
}

#[test]
fn perfect_judge_has_zero_rates() {
    let cases = vec![
        case("b1", CASE_SHOULD_REJECT, VERDICT_REJECTED),
        case("b2", CASE_SHOULD_REJECT, VERDICT_REJECTED),
        case("g1", CASE_SHOULD_ACCEPT, VERDICT_ACCEPTED),
        case("g2", CASE_SHOULD_ACCEPT, VERDICT_ACCEPTED),
    ];
    let cal = calibrate_judge(&request(cases)).unwrap();
    assert_eq!(cal.false_accept.rate, 0.0);
    assert_eq!(cal.false_accept.n, 2);
    assert_eq!(cal.false_reject.rate, 0.0);
    assert_eq!(cal.false_reject.n, 2);
    assert!(calibration_violations(&cal).is_empty());
}

#[test]
fn false_accept_rate_counts_bad_accepted() {
    let cases = vec![
        case("b1", CASE_SHOULD_REJECT, VERDICT_ACCEPTED),
        case("b2", CASE_SHOULD_REJECT, VERDICT_REJECTED),
        case("g1", CASE_SHOULD_ACCEPT, VERDICT_ACCEPTED),
    ];
    let cal = calibrate_judge(&request(cases)).unwrap();
    assert_eq!(cal.false_accept.successes, 1);
    assert_eq!(cal.false_accept.n, 2);
    assert_eq!(cal.false_accept.rate, 0.5);
    assert_eq!(cal.false_reject.rate, 0.0);
}

#[test]
fn false_reject_rate_counts_good_rejected() {
    let cases = vec![
        case("b1", CASE_SHOULD_REJECT, VERDICT_REJECTED),
        case("g1", CASE_SHOULD_ACCEPT, VERDICT_REJECTED),
        case("g2", CASE_SHOULD_ACCEPT, VERDICT_ACCEPTED),
    ];
    let cal = calibrate_judge(&request(cases)).unwrap();
    assert_eq!(cal.false_reject.successes, 1);
    assert_eq!(cal.false_reject.n, 2);
    assert_eq!(cal.false_reject.rate, 0.5);
}

#[test]
fn tampered_rate_is_flagged() {
    let cases = vec![
        case("b1", CASE_SHOULD_REJECT, VERDICT_ACCEPTED),
        case("b2", CASE_SHOULD_REJECT, VERDICT_REJECTED),
    ];
    let mut cal = calibrate_judge(&request(cases)).unwrap();
    cal.false_accept.rate = 0.0; // 谎报误收率为 0
    let violations = calibration_violations(&cal);
    assert!(violations.iter().any(|v| v.contains("false_accept.rate") && v.contains("复算")), "{violations:?}");
}

#[test]
fn tampered_ci_is_flagged() {
    let cases = vec![case("b1", CASE_SHOULD_REJECT, VERDICT_ACCEPTED)];
    let mut cal = calibrate_judge(&request(cases)).unwrap();
    cal.false_accept.ci_high = 0.0;
    let violations = calibration_violations(&cal);
    assert!(violations.iter().any(|v| v.contains("ci_high")), "{violations:?}");
}

#[test]
fn tampered_sample_count_is_flagged() {
    let cases = vec![case("b1", CASE_SHOULD_REJECT, VERDICT_ACCEPTED)];
    let mut cal = calibrate_judge(&request(cases)).unwrap();
    cal.false_accept.n = 99;
    let violations = calibration_violations(&cal);
    assert!(violations.iter().any(|v| v.contains("false_accept.n")), "{violations:?}");
}

#[test]
fn empty_cases_is_error() {
    let err = calibrate_judge(&request(vec![])).unwrap_err();
    assert!(err.reason().contains("cases"));
}

#[test]
fn invalid_z_is_error() {
    let mut req = request(vec![case("b1", CASE_SHOULD_REJECT, VERDICT_REJECTED)]);
    req.z = 0.0;
    assert!(calibrate_judge(&req).is_err());
}

#[test]
fn empty_code_version_is_flagged() {
    let cases = vec![case("b1", CASE_SHOULD_REJECT, VERDICT_REJECTED)];
    let mut cal = calibrate_judge(&request(cases)).unwrap();
    cal.code_version = " ".into();
    let violations = calibration_violations(&cal);
    assert!(violations.iter().any(|v| v.contains("code_version")), "{violations:?}");
}

#[test]
fn duplicate_case_id_is_flagged() {
    let cases = vec![
        case("b1", CASE_SHOULD_REJECT, VERDICT_REJECTED),
        case("b1", CASE_SHOULD_REJECT, VERDICT_REJECTED),
    ];
    let cal = calibrate_judge(&request(cases)).unwrap();
    let violations = calibration_violations(&cal);
    assert!(violations.iter().any(|v| v.contains("重复")), "{violations:?}");
}