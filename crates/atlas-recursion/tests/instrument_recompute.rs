//! The Rust-side recomputation of the standing instrument gate, measured against the
//! standard the Python gate locks.

use std::path::Path;

use atlas_recursion::rsi::specimen_round::instrument::InstrumentCertificate;
use atlas_recursion::rsi::specimen_round::instrument_recompute::recompute;
use atlas_recursion::rsi::specimen_round::instrument_standard::{
    embedded, CalibrationStandard, STANDARD_JSON,
};
use serde_json::Value;

fn artifact() -> CalibrationStandard {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../atlas_runtime/data/f3_calibration_standard.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    CalibrationStandard::from_json(&text).expect("the artifact parses")
}

fn certificate(questions: &[&str]) -> InstrumentCertificate {
    InstrumentCertificate {
        standard_id: "f3.calibration_standard.v1".into(),
        truth_digest:
            "sha256:926d81070b4ca4978f9959960a2f6802c6657b54b137f6cb052ad2e7ac759f58".into(),
        instrument_id: "atlas.fictional_model_gate".into(),
        placebo_readings: questions
            .iter()
            .map(|question| {
                (
                    format!("atlas.fictional_model_gate/{question}"),
                    "0".to_string(),
                )
            })
            .collect(),
        verdict: "pass".into(),
    }
}

#[test]
fn the_embedded_standard_is_the_artifact_on_disk() {
    let standard = embedded().expect("the embedded standard parses");
    let on_disk = artifact();
    assert_eq!(standard, &on_disk);
    let text = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../atlas_runtime/data/f3_calibration_standard.json"),
    )
    .expect("the artifact reads");
    assert_eq!(text, STANDARD_JSON);
    let raw: Value = serde_json::from_str(STANDARD_JSON).expect("the artifact is JSON");
    assert_eq!(
        serde_json::to_value(standard).expect("the typed reading serializes"),
        raw
    );
}

#[test]
fn the_recomputed_verdict_is_a_pass() {
    let verdict = recompute(&artifact());
    assert_eq!(verdict.status, "pass", "{:?}", verdict.violations);
    assert!(verdict.violations.is_empty());
}

#[test]
fn every_placebo_reading_is_exactly_zero() {
    let verdict = recompute(&artifact());
    assert_eq!(verdict.placebo.len(), 3);
    for row in &verdict.placebo {
        assert_eq!(row.observed, "0", "{}", row.question);
        assert!(row.exactly_zero, "{}", row.question);
    }
}

#[test]
fn the_recomputed_truth_is_the_locked_truth() {
    let standard = artifact();
    let verdict = recompute(&standard);
    for (question, expected) in &standard.truth.readings {
        assert_eq!(
            verdict.recomputed_truth.get(question).map(String::as_str),
            Some(expected.expected.as_str()),
            "{question}"
        );
        assert_eq!(
            verdict.readings.get(question).map(String::as_str),
            Some(expected.expected.as_str()),
            "{question}"
        );
    }
}

#[test]
fn the_digest_names_the_locked_truth() {
    let standard = artifact();
    assert_eq!(
        standard.recomputed_truth_digest(),
        standard.truth_digest,
        "the canonical digest of the truth must be the digest the standard carries"
    );
}

#[test]
fn the_classifications_are_the_locked_classifications() {
    let standard = artifact();
    let verdict = recompute(&standard);
    assert_eq!(verdict.classifications, standard.truth.classifications);
}

#[test]
fn a_placebo_axis_that_is_no_longer_inert_is_convicted() {
    let mut standard = artifact();
    for axis in &mut standard.construction.continuous_dag.axes {
        if axis.name == "k_v2" {
            axis.coefficient = Some("1".to_string());
        }
    }
    let verdict = recompute(&standard);
    assert_eq!(verdict.status, "fail");
    assert!(
        verdict
            .violations
            .iter()
            .any(|item| item.contains("must be exactly zero")),
        "{:?}",
        verdict.violations
    );
}

#[test]
fn an_inert_axis_that_carries_a_term_is_convicted() {
    let mut standard = artifact();
    standard.construction.multilinear.terms.push(
        atlas_recursion::rsi::specimen_round::instrument_standard::MultilinearTerm {
            axes: vec!["z".to_string()],
            coefficient: vec!["1".to_string()],
        },
    );
    let verdict = recompute(&standard);
    assert_eq!(verdict.status, "fail");
    assert!(
        verdict
            .violations
            .iter()
            .any(|item| item.contains("no inert axis")),
        "{:?}",
        verdict.violations
    );
    assert!(
        verdict
            .violations
            .iter()
            .any(|item| item.contains("must be exactly zero")),
        "{:?}",
        verdict.violations
    );
}

#[test]
fn two_inert_axes_are_refused_as_ambiguous() {
    let mut standard = artifact();
    standard
        .construction
        .multilinear
        .axes
        .push("w".to_string());
    standard
        .construction
        .multilinear
        .axes
        .push("v".to_string());
    let verdict = recompute(&standard);
    assert_eq!(verdict.status, "fail");
    assert!(
        verdict
            .violations
            .iter()
            .any(|item| item.contains("3 inert axes")),
        "{:?}",
        verdict.violations
    );
}

#[test]
fn an_edited_truth_is_convicted_by_its_digest() {
    let mut standard = artifact();
    standard
        .truth
        .readings
        .get_mut("shapley.active_x")
        .expect("the locked truth defines the question")
        .expected = "9".to_string();
    let verdict = recompute(&standard);
    assert_eq!(verdict.status, "fail");
    assert!(
        verdict
            .violations
            .iter()
            .any(|item| item.contains("does not name the truth it carries")),
        "{:?}",
        verdict.violations
    );
}

#[test]
fn a_certificate_must_cover_every_placebo_question_of_its_standard() {
    let problems = atlas_recursion::rsi::specimen_round::instrument::certificate_violations_against(
        &certificate(&["dag.derivative.placebo_k_v2"]),
    );
    assert_eq!(problems.len(), 2, "{problems:?}");
    assert!(problems
        .iter()
        .all(|item| item.contains("carries no placebo reading")));

    let complete = certificate(&[
        "dag.derivative.placebo_k_v2",
        "oracle.placebo_effect",
        "shapley.placebo_z",
    ]);
    assert!(atlas_recursion::rsi::specimen_round::instrument::certificate_violations_against(
        &complete
    )
    .is_empty());
}

#[test]
fn a_certificate_naming_another_standard_is_refused() {
    let mut receipt = certificate(&[
        "dag.derivative.placebo_k_v2",
        "oracle.placebo_effect",
        "shapley.placebo_z",
    ]);
    receipt.standard_id = "f3.calibration_standard.v0".into();
    let problems = atlas_recursion::rsi::specimen_round::instrument::certificate_violations_against(
        &receipt,
    );
    assert!(
        problems
            .iter()
            .any(|item| item.contains("which this build does not carry")),
        "{problems:?}"
    );
}
