use super::feedback::{observe, Branch, LogMass, Need, RoundObservation, SCHEMA_ROUND_OBSERVATION};
use super::*;

fn candidate(id: &str, layout: &str, estimate: Option<f64>) -> Candidate {
    Candidate {
        id: id.into(),
        layout: layout.into(),
        scores: estimate.into_iter().map(|x| ("loss".into(), x)).collect(),
    }
}

fn request() -> RoundRequest {
    RoundRequest {
        schema: SCHEMA_ROUND_REQUEST.into(),
        frame: RoundFrame {
            study: "experiment".into(),
            lineage: "body".into(),
            checkpoint: "parent".into(),
            round: 1,
            stage: Stage::Development,
        },
        policy: Policy {
            layout_weights: [("ordinary".into(), 1.0), ("overlap".into(), 1.0)].into(),
            instrument_utility: [("order".into(), 0.0), ("risk".into(), 0.0)].into(),
        },
        prior_feedback: None,
        strategies: vec![
            Strategy {
                id: "order".into(),
                score: None,
            },
            Strategy {
                id: "risk".into(),
                score: Some("loss".into()),
            },
        ],
        challenge_score: Some("loss".into()),
        calibration: Window {
            budget: 3,
            candidates: vec![
                candidate("first", "ordinary", Some(-1.0)),
                candidate("last-scored", "overlap", Some(-0.2)),
                candidate("unmeasured", "overlap", None),
            ],
        },
        challenges: Window {
            budget: 2,
            candidates: vec![
                candidate("test", "overlap", Some(2.0)),
                candidate("same-score", "ordinary", Some(2.0)),
            ],
        },
        caliber: Caliber {
            minimum_old_parent_mass: 0.85,
            retention_band_nats: 0.1,
            retention_cost: 4.0,
            counterexample_weight: 1.0,
            log_mass_error_nats: 0.001,
        },
        provenance: "forecast-receipt".into(),
    }
}

fn branch(probe: Option<&str>, checkpoint: &str, old: f64, new: f64) -> Branch {
    Branch {
        probe: probe.map(str::to_owned),
        checkpoint: checkpoint.into(),
        log_mass: LogMass { old, new },
    }
}

fn observations(round: &SpecimenRound) -> RoundObservation {
    RoundObservation {
        schema: SCHEMA_ROUND_OBSERVATION.into(),
        proposal: round.report_digest.clone(),
        parent_checkpoint: "parent".into(),
        challenge: "test".into(),
        parent_log_mass: LogMass {
            old: -0.02,
            new: -2.0,
        },
        baseline: Some(branch(None, "base", -0.9, -1.0)),
        trials: [
            ("order".into(), branch(Some("first"), "actual", -0.7, -0.5)),
            (
                "risk".into(),
                branch(Some("last-scored"), "comparison", -0.04, -1.1),
            ),
        ]
        .into(),
        repair: None,
        provenance: "independent-forward".into(),
    }
}

#[test]
fn measured_counterexample_changes_both_policies_and_locks_the_next_parent() {
    let mut request = request();
    let first = propose(&request, None).unwrap();
    assert_eq!(first.value.challenge.as_deref(), Some("test"));
    assert_eq!(first.value.instrument.as_deref(), Some("order"));
    assert_eq!(first.value.probes["risk"].as_deref(), Some("last-scored"));
    assert_eq!(first.value.supplied_scores, 4);
    let mut observed = observations(&first);
    let partial = observe(&first, &observed).unwrap();
    assert_eq!(
        partial.value.needs,
        vec![Need::Repair {
            probe: "test".into()
        }]
    );
    assert!(partial.value.next_policy.is_none());

    observed.repair = Some(branch(Some("test"), "repair", -0.021, -1.1));
    let measured = observe(&first, &observed).unwrap();
    assert!(measured.value.counterexample_certified);
    assert_eq!(measured.value.next_checkpoint.as_deref(), Some("actual"));
    assert_eq!(measured.value.next_instrument.as_deref(), Some("risk"));
    request.policy = measured.value.next_policy.clone().unwrap();
    assert_eq!(request.policy.layout_weights["overlap"], 2.0);
    request.frame.round += 1;
    request.prior_feedback = Some(measured.report_digest.clone());
    assert!(propose(&request, Some(&measured)).is_err());
    request.frame.checkpoint = "actual".into();
    let next = propose(&request, Some(&measured)).unwrap();
    assert_eq!(next.value.instrument.as_deref(), Some("risk"));
    assert!(propose(&request, None).is_err());
    let mut altered = measured.clone();
    altered.value.counterexample_certified = false;
    assert!(!feedback::violations(&altered).is_empty());
    assert!(propose(&request, Some(&altered)).is_err());
}

#[test]
fn a_certified_round_carries_the_instrument_receipt_and_a_broken_one_is_refused() {
    use super::instrument::{InstrumentCertificate, VERDICT_PASS};

    let request = request();
    let certificate = InstrumentCertificate {
        standard_id: "f3.calibration_standard.v1".into(),
        truth_digest:
            "sha256:926d81070b4ca4978f9959960a2f6802c6657b54b137f6cb052ad2e7ac759f58".into(),
        instrument_id: "atlas.fictional_model_gate".into(),
        placebo_readings: [
            ("gate/dag.derivative.placebo_k_v2".to_string(), "0".to_string()),
            ("gate/oracle.placebo_effect".to_string(), "0".to_string()),
            ("gate/shapley.placebo_z".to_string(), "0".to_string()),
        ]
        .into_iter()
        .collect(),
        verdict: VERDICT_PASS.into(),
    };

    let uncertified = propose(&request, None).unwrap();
    assert!(uncertified.instrument_certificate.is_none());

    let round = propose_certified(&request, None, &certificate).unwrap();
    let carried = round.instrument_certificate.as_ref().unwrap();
    assert_eq!(carried.instrument_id, "atlas.fictional_model_gate");
    assert!(violations(&round).is_empty());

    let observed = observations(&round);
    let feedback = observe(&round, &observed).unwrap();
    assert_eq!(
        feedback
            .proposal
            .instrument_certificate
            .as_ref()
            .unwrap()
            .instrument_id,
        "atlas.fictional_model_gate"
    );

    let mut broken = certificate.clone();
    broken
        .placebo_readings
        .insert("gate/shapley.placebo_z".into(), "1e-15".into());
    let error = propose_certified(&request, None, &broken).unwrap_err();
    assert!(error.contains("must be exactly zero"), "{}", error);

    let mut failed = certificate.clone();
    failed.verdict = "fail".into();
    let error = propose_certified(&request, None, &failed).unwrap_err();
    assert!(error.contains("certificate is invalid"), "{}", error);

    // the recomputation kernel refuses a round whose receipt was tampered with: that
    // is what makes the receipt auditable by atlas check.
    let mut tampered = round.clone();
    tampered
        .instrument_certificate
        .as_mut()
        .unwrap()
        .placebo_readings
        .insert("gate/shapley.placebo_z".into(), "1e-15".into());
    assert!(!violations(&tampered).is_empty());
}

#[test]
fn unresolved_old_task_and_frozen_observations_cannot_train_the_policy() {
    let mut request = request();
    let round = propose(&request, None).unwrap();
    let mut observed = observations(&round);
    observed.parent_log_mass.old = request.caliber.minimum_old_parent_mass.ln();
    let measured = observe(&round, &observed).unwrap();
    assert!(!measured.value.acquired_old);
    assert_eq!(measured.value.next_policy.as_ref(), Some(&request.policy));
    assert!(measured
        .value
        .trials
        .values()
        .all(|row| row.utility.is_none()));

    observed.trials.get_mut("risk").unwrap().probe = Some("first".into());
    assert!(observe(&round, &observed).is_err());
    request.frame.stage = Stage::Frozen;
    let frozen = propose(&request, None).unwrap();
    observed.proposal.clone_from(&frozen.report_digest);
    assert!(observe(&frozen, &observed).is_err());
}

#[test]
fn infeasible_repairs_and_missing_scores_are_separate_from_certified_evidence() {
    let mut request = request();
    request
        .calibration
        .candidates
        .iter_mut()
        .for_each(|row| row.scores.clear());
    let round = propose(&request, None).unwrap();
    assert_eq!(round.value.probes["risk"], None);
    let mut observed = observations(&round);
    observed.trials.remove("risk");
    observed.repair = Some(branch(Some("test"), "repair", -0.119, -1.1));
    let measured = observe(&round, &observed).unwrap();
    assert!(!measured.value.counterexample_certified);
    assert_eq!(
        measured.value.needs,
        vec![Need::StrategyProbe {
            strategy: "risk".into()
        }]
    );
    assert!(measured.value.next_policy.is_none());
}
