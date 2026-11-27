use super::*;
use crate::plan::tests_support::complete_definition;

fn records() -> ExecutionSet {
    ExecutionSet {
        executed: vec![
            ExecutionRecord { arm_id: "base".into(), statistic: "nll_delta".into(), samples: 32, seed: 7, value: Some(0.0), unit: Some("nat/token".into()) },
            ExecutionRecord { arm_id: "donor_correct".into(), statistic: "nll_delta".into(), samples: 32, seed: 7, value: Some(0.31), unit: Some("nat/token".into()) },
            ExecutionRecord { arm_id: "donor_reversed".into(), statistic: "nll_delta".into(), samples: 32, seed: 7, value: Some(0.02), unit: Some("nat/token".into()) },
        ],
        reported_statistics: vec!["nll_delta".into()],
    }
}

#[test]
fn conformant_execution_is_protocol_valid_but_never_concludes() {
    let plan = ExperimentPlan::plan(complete_definition());
    let review = review(&plan, &records());
    assert_eq!(review.protocol, "valid");
    assert_eq!(review.conclusion, "undetermined");
    assert!(review.conclusion_reason.contains("不能由"));
}

#[test]
fn missing_negative_control_record_is_invalid() {
    let plan = ExperimentPlan::plan(complete_definition());
    let mut set = records();
    set.executed.retain(|r| r.arm_id != "donor_reversed");
    let review = review(&plan, &set);
    assert_eq!(review.protocol, "invalid");
    assert!(review.checks.iter().any(|c| c.id == "control_present" && c.status == "violated"));
}

#[test]
fn post_hoc_endpoint_is_rejected() {
    let plan = ExperimentPlan::plan(complete_definition());
    let mut set = records();
    set.reported_statistics.push("surprise_metric".into());
    let review = review(&plan, &set);
    assert_eq!(review.protocol, "invalid");
    assert!(review.checks.iter().any(|c| c.id == "no_post_hoc_endpoint" && c.status == "violated"));
}

#[test]
fn insufficient_samples_stay_undetermined() {
    let plan = ExperimentPlan::plan(complete_definition());
    let mut set = records();
    set.executed[0].samples = 4;
    let review = review(&plan, &set);
    assert_eq!(review.protocol, "undetermined");
    assert!(review.checks.iter().any(|c| c.id == "sample_size" && c.status == "undetermined"));
}

#[test]
fn seed_mismatch_is_invalid() {
    let plan = ExperimentPlan::plan(complete_definition());
    let mut set = records();
    set.executed[1].seed = 99;
    let review = review(&plan, &set);
    assert_eq!(review.protocol, "invalid");
    assert!(review.checks.iter().any(|c| c.id == "seed" && c.status == "violated"));
}

#[test]
fn unplanned_arm_is_invalid() {
    let plan = ExperimentPlan::plan(complete_definition());
    let mut set = records();
    set.executed.push(ExecutionRecord {
        arm_id: "extra".into(),
        statistic: "nll_delta".into(),
        samples: 32,
        seed: 7,
        value: Some(0.4),
        unit: Some("nat/token".into()),
    });
    let review = review(&plan, &set);
    assert!(review.checks.iter().any(|c| c.id == "arm_known" && c.status == "violated"));
}

#[test]
fn missing_primary_value_is_reported_not_zeroed() {
    let plan = ExperimentPlan::plan(complete_definition());
    let mut set = records();
    set.executed[1].value = None;
    let review = review(&plan, &set);
    assert!(review.checks.iter().any(|c| c.id == "primary_measured" && c.status == "missing"));
    assert_eq!(review.protocol, "undetermined");
}

#[test]
fn review_roundtrips_through_json() {
    let plan = ExperimentPlan::plan(complete_definition());
    let review = review(&plan, &records());
    let text = serde_json::to_string(&review).unwrap();
    let back: ExperimentReview = serde_json::from_str(&text).unwrap();
    assert_eq!(back, review);
}
