use super::readout::{
    Anchor, Answer, Probe, ReadoutCaliber, ReadoutStepRequest, RepairSplit, StepStatus,
};
use super::*;

fn probe(id: &str, features: Vec<f64>, answer: usize) -> Probe {
    Probe {
        id: id.into(),
        features,
        logits: vec![0.0, 0.0],
        answer: Answer::Single(answer),
    }
}

fn fixture() -> ReadoutStepRequest {
    let old = |probe: Probe| Anchor {
        reference_logits: probe.logits.clone(),
        probe,
        loss_limit: 0.125,
    };
    ReadoutStepRequest {
        schema: readout::SCHEMA_READOUT_STEP_REQUEST.into(),
        run_id: "repair".into(),
        frame: "frozen feature coordinates / [0, 1]".into(),
        checkpoint: "parent".into(),
        reference_checkpoint: "parent".into(),
        split: RepairSplit::Dev,
        target: probe("weak", vec![1.0, 1.0, 1.0], 1),
        anchors: vec![
            old(probe("limits", vec![1.0, 0.0, 0.0], 0)),
            old(probe("helps", vec![0.0, 1.0, 0.0], 1)),
        ],
        preserve_rows: vec![vec![0.0, 0.0, 1.0]],
        fixed_anchors: vec![],
        direction: Some(vec![vec![-1.0, -1.0, -5.0], vec![1.0, 1.0, 5.0]]),
        caliber: ReadoutCaliber {
            max_step: 1.0,
            max_bisections: 25,
            rate: 0.5,
            relative_cutoff: 1e-12,
            logit_tolerance: 1e-9,
            loss_error_bound: 1e-10,
        },
        provenance: "synthetic fixture".into(),
    }
}

fn event_probe(id: &str, features: [f64; 3], logits: [f64; 3], answer: Answer) -> Probe {
    Probe {
        id: id.into(),
        features: features.to_vec(),
        logits: logits.to_vec(),
        answer,
    }
}

fn measured_anchor(probe: Probe, loss_limit: f64) -> Anchor {
    Anchor {
        reference_logits: probe.logits.clone(),
        probe,
        loss_limit,
    }
}

#[test]
fn searches_disconnected_feasible_endpoints_for_accepted_sets() {
    let mut request = fixture();
    request.target = event_probe(
        "gain",
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        Answer::Set(vec![0, 2]),
    );
    request.anchors = vec![
        measured_anchor(
            event_probe(
                "two basins",
                [0.0, 1.0, 0.0],
                [4.0, 0.0, -16.0],
                Answer::Set(vec![0, 2]),
            ),
            0.075,
        ),
        measured_anchor(
            event_probe(
                "last feasible",
                [0.0, 0.0, 1.0],
                [0.0; 3],
                Answer::Single(1),
            ),
            ((0.96_f64.exp() + 2.0) / 3.0).ln(),
        ),
    ];
    request.preserve_rows.clear();
    request.direction = Some(vec![
        vec![3.0, -20.0, 1.0],
        vec![0.0; 3],
        vec![3.0, 20.0, 0.0],
    ]);
    request.caliber.max_bisections = 80;
    let proposal = readout::propose(&request).unwrap();
    let value = &proposal.value;
    let s = value.step.unwrap();
    assert!(s >= 0.94 && s <= 0.96, "{value:?}");
    assert_eq!(value.lower, None, "no connected-prefix claim");
    assert_eq!(value.target_minimum, None, "no convex minimum bracket");
    let coverage = value.event_search.as_ref().unwrap();
    let optimal_nll = (2.0_f64.exp() / (2.0 * (3.0 * 0.96_f64).exp())).ln_1p();
    assert!(coverage.target_nll_lower_bound <= optimal_nll);
    assert!(value.forecast[0].nll >= optimal_nll);
    assert!(value.line_evaluations <= 82);
    let observation = DynamicFeedbackRequest {
        schema: SCHEMA_DYNAMIC_FEEDBACK_REQUEST.into(),
        proposal_digest: proposal.proposal_digest.clone(),
        frame: request.frame.clone(),
        parent_checkpoint: request.checkpoint.clone(),
        child_checkpoint: "independent child".into(),
        applied_step: s,
        readings: [
            ("gain", [3.0 * s, 2.0, 3.0 * s]),
            ("two basins", [4.0 - 20.0 * s, 0.0, -16.0 + 20.0 * s]),
            ("last feasible", [s, 0.0, 0.0]),
        ]
        .into_iter()
        .map(|(id, logits)| ChildReading {
            id: id.into(),
            logits: logits.to_vec(),
        })
        .collect(),
        additional_anchor_budget: 1,
        provenance: "direct affine forward".into(),
    };
    let feedback = evaluate_dynamic_feedback(&proposal, &observation).unwrap();
    assert_eq!(
        feedback.value.status,
        FeedbackStatus::ConsistentWithForecast
    );
    assert_eq!(feedback.value.probes[1].old_loss_within_band, Some(true));
}

#[test]
fn sees_improvement_beyond_initial_rise_and_preserves_an_extremely_rare_event() {
    let mut request = fixture();
    request.preserve_rows.clear();
    request.target = event_probe(
        "two answers",
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -9.0],
        Answer::Set(vec![0, 2]),
    );
    request.anchors = vec![measured_anchor(
        event_probe("unchanged", [0.0; 3], [0.0; 3], Answer::Single(0)),
        0.1,
    )];
    request.direction = Some(vec![
        vec![0.0; 3],
        vec![4.0, 0.0, 0.0],
        vec![16.0, 0.0, 0.0],
    ]);
    let result = readout::propose(&request).unwrap();
    assert_eq!(result.value.step, Some(1.0));
    assert!(result.value.predicted_gain_nats.unwrap() > 0.6);

    request.direction = None;
    request.target.logits = vec![-1000.0, 0.0, -999.0];
    let proposal = readout::propose(&request).unwrap();
    let dir = &proposal.value.direction;
    assert!(dir[0][0] > 0.0 && dir[1][0] < 0.0 && dir[2][0] > 0.0);
    assert!(proposal.value.forecast[0].nll.is_finite());
    assert!(proposal.value.predicted_gain_nats.unwrap() > 0.5);

    request.target.answer = Answer::Set(vec![0, 1, 2]);
    let all = readout::propose(&request).unwrap();
    assert_eq!(all.value.status, StepStatus::NoResolvedGain);
    assert_eq!(all.value.forecast[0].nll, 0.0);

    let accepted = Answer::Set(vec![0, 2]);
    let common_offset = probe_nll(&[1e30; 3], &accepted).unwrap();
    assert!((common_offset - 0.5_f64.ln_1p()).abs() < 1e-15);
    let tiny = probe_nll(&[0.0, -60.0, 0.0], &accepted).unwrap();
    assert!((tiny / ((-60.0_f64).exp() / 2.0) - 1.0).abs() < 1e-13);
}

fn measure(proposal: &ReadoutStep) -> DynamicFeedbackRequest {
    let alpha = proposal.value.step.unwrap();
    // Independent forward for this fixture's known projected direction.
    let logits = |scale: f64| vec![-scale * alpha, scale * alpha];
    DynamicFeedbackRequest {
        schema: SCHEMA_DYNAMIC_FEEDBACK_REQUEST.into(),
        proposal_digest: proposal.proposal_digest.clone(),
        frame: proposal.request.frame.clone(),
        parent_checkpoint: "parent".into(),
        child_checkpoint: "child".into(),
        applied_step: alpha,
        readings: vec![
            ChildReading {
                id: "helps".into(),
                logits: logits(1.0),
            },
            ChildReading {
                id: "weak".into(),
                logits: logits(2.0),
            },
            ChildReading {
                id: "limits".into(),
                logits: logits(1.0),
            },
        ],
        additional_anchor_budget: 1,
        provenance: "independent child forward".into(),
    }
}

#[test]
fn finds_the_old_prompt_that_bounds_the_projected_line() {
    let request = fixture();
    let proposal = readout::propose(&request).unwrap();
    let band = request.anchors[0].loss_limit - request.caliber.loss_error_bound;
    // NLL(alpha) = ln(1 + exp(2 alpha)), so this boundary is closed form.
    let exact = (2.0 * band.exp() - 1.0).ln() / 2.0;
    let result = &proposal.value;
    assert_eq!(result.status, StepStatus::Proposed);
    assert_eq!(result.limiting_anchors, ["limits"]);
    assert_eq!(result.line_evaluations, 27);
    assert_eq!(
        result.direction,
        [vec![-1.0, -1.0, 0.0], vec![1.0, 1.0, 0.0]]
    );
    let lower = result.step.unwrap();
    let upper = result.upper.unwrap();
    assert!(lower <= exact && exact < upper);
    assert!(upper - lower <= 2_f64.powi(-25));
    assert!(result.forecast[1].old_loss.unwrap() <= band);
    assert!(readout::violations(&proposal).is_empty());
}

#[test]
fn improves_at_an_interior_step_even_when_the_feasible_endpoint_loses() {
    let mut request = fixture();
    request.target.features = vec![1.0, 0.0, 0.0];
    request.target.logits = vec![0.0, 0.0, -2.0];
    request.target.answer = Answer::Single(0);
    request.anchors.truncate(1);
    let anchor = &mut request.anchors[0];
    anchor.probe.answer = Answer::Single(1);
    anchor.probe.logits = vec![0.0, 0.0, -20.0];
    anchor.reference_logits = anchor.probe.logits.clone();
    anchor.loss_limit = 10.0;
    request.direction = Some(vec![
        vec![0.0, 0.0, 0.0],
        vec![-5.0, 0.0, 0.0],
        vec![5.0, 0.0, 0.0],
    ]);
    let proposal = readout::propose(&request).unwrap();
    let result = &proposal.value;
    assert_eq!(result.lower, Some(1.0));
    assert_eq!(result.status, StepStatus::Proposed);
    assert!((result.step.unwrap() - 0.2).abs() < 1e-7);
    assert_eq!(result.forecast_step, result.step.unwrap());
    let bracket = result.target_minimum.as_ref().unwrap();
    assert!(bracket.lower <= 0.2 && 0.2 <= bracket.upper);
    assert!(((-result.forecast[0].nll).exp() - 0.5761168847658291).abs() < 1e-12);

    // A later bound can be present without being the relevant reason for choosing the step.
    request.anchors[0].loss_limit = 1.8;
    let proposal = readout::propose(&request).unwrap();
    assert_eq!(proposal.value.limiting_anchors, ["limits"]);
    let step = proposal.value.step.unwrap();
    assert!(step < proposal.value.lower.unwrap());
    let mut observation = measure(&proposal);
    observation.readings = vec![
        ChildReading {
            id: "weak".into(),
            logits: vec![0.0, -5.0 * step, -2.0 + 5.0 * step],
        },
        ChildReading {
            id: "limits".into(),
            logits: vec![0.0, -5.0 * step, -20.0 + 5.0 * step],
        },
    ];
    let feedback = evaluate_dynamic_feedback(&proposal, &observation).unwrap();
    assert_eq!(
        feedback.value.status,
        FeedbackStatus::ConsistentWithForecast
    );
    assert!(feedback.value.added_anchors.is_empty());
    assert!(feedback.value.next.is_none());
}

#[test]
fn a_declared_fixed_row_drift_limit_can_make_a_shorter_step_feasible() {
    let mut request = fixture();
    request.preserve_rows.push(vec![0.01, 0.0, 0.0]);
    request.caliber.relative_cutoff = 0.1; // Drop the small singular direction.
    request.caliber.logit_tolerance = 0.001;
    let proposal = readout::propose(&request).unwrap();
    let value = &proposal.value;
    assert_eq!(value.status, StepStatus::Proposed);
    assert!(value.limited_by_logit_drift);
    assert!(value.limiting_anchors.is_empty());
    let step = value.step.unwrap();
    assert!((step - 0.1).abs() < 1e-7);
    assert!(value.fixed_logit_drift.unwrap() <= request.caliber.logit_tolerance);
}

#[test]
fn observed_child_drives_the_next_direction_and_the_old_reference_is_not_reset() {
    let initial = readout::propose(&fixture()).unwrap();
    let mut observed = measure(&initial);
    observed.readings[1].logits[0] += 5e-10; // admissible, but distinct from the forecast
    let feedback = evaluate_dynamic_feedback(&initial, &observed).unwrap();
    assert_eq!(
        feedback.value.status,
        FeedbackStatus::ConsistentWithForecast
    );
    assert_eq!(feedback.value.added_anchors, ["limits"]);
    let next = feedback.value.next.as_ref().unwrap();
    assert_eq!(next.request.checkpoint, "child");
    assert_eq!(next.request.reference_checkpoint, "parent");
    assert_eq!(next.request.target.logits, observed.readings[1].logits);
    assert_eq!(next.request.anchors[0].reference_logits, [0.0, 0.0]);
    assert_eq!(
        next.request.anchors[0].probe.logits,
        observed.readings[2].logits
    );
    assert_eq!(next.value.step, Some(1.0));
    assert!(next.value.upper.is_none());
    assert_eq!(next.value.fixed_logit_drift, Some(0.0));
    assert_eq!(next.value.forecast[1].logits, observed.readings[2].logits);
    assert!(next.value.predicted_gain_nats.unwrap() > 0.0);
    assert!(dynamic_feedback_violations(&feedback).is_empty());
}

#[test]
fn mismatched_and_missing_observations_cannot_become_follow_up_proposals() {
    let proposal = readout::propose(&fixture()).unwrap();
    let mut measured = measure(&proposal);
    measured.readings.remove(0);
    let partial = evaluate_dynamic_feedback(&proposal, &measured).unwrap();
    assert_eq!(partial.value.status, FeedbackStatus::Missing);
    assert_eq!(partial.value.missing_probes, ["helps"]);
    assert!(partial.value.next.is_none());
    assert!(partial.value.observed_gain_nats.is_some());
    assert_eq!(
        partial.value.next_observations,
        [ObservationNeed::ChildLogits {
            probes: vec!["helps".into()]
        },]
    );

    measured.readings[0].logits[0] += 1.0;
    let mismatch = evaluate_dynamic_feedback(&proposal, &measured).unwrap();
    assert_eq!(mismatch.value.status, FeedbackStatus::ForecastMismatch);
    assert!(mismatch.value.next.is_none());
    assert_eq!(
        mismatch.value.next_observations,
        [
            ObservationNeed::ChildLogits {
                probes: vec!["helps".into()]
            },
            ObservationNeed::ReadoutPair {
                probes: vec!["weak".into()]
            },
        ]
    );

    let mut measured = measure(&proposal);
    measured.additional_anchor_budget = 0;
    let limited = evaluate_dynamic_feedback(&proposal, &measured).unwrap();
    assert_eq!(limited.value.status, FeedbackStatus::ConsistentWithForecast);
    assert!(limited.value.next.is_none());
}

#[test]
fn rejects_rebound_receipts_sealed_requests_and_forged_proposals() {
    let request = fixture();
    let mut json = serde_json::to_value(&request).unwrap();
    json["split"] = serde_json::json!("sealed");
    assert!(serde_json::from_value::<ReadoutStepRequest>(json).is_err());
    let mut proposal = readout::propose(&request).unwrap();
    let mut measured = measure(&proposal);
    for bad in [
        DynamicFeedbackRequest {
            parent_checkpoint: "stale".into(),
            ..measured.clone()
        },
        DynamicFeedbackRequest {
            frame: "other frame".into(),
            ..measured.clone()
        },
        DynamicFeedbackRequest {
            applied_step: 0.0,
            ..measured.clone()
        },
        DynamicFeedbackRequest {
            proposal_digest: "other proposal".into(),
            ..measured.clone()
        },
    ] {
        assert!(evaluate_dynamic_feedback(&proposal, &bad).is_err());
    }
    let mut altered_report = evaluate_dynamic_feedback(&proposal, &measured).unwrap();
    altered_report.value.added_anchors.clear();
    assert!(!dynamic_feedback_violations(&altered_report).is_empty());
    measured.readings.push(measured.readings[0].clone());
    assert!(evaluate_dynamic_feedback(&proposal, &measured).is_err());
    proposal.value.limiting_anchors.clear();
    assert!(!readout::violations(&proposal).is_empty());
    assert!(evaluate_dynamic_feedback(&proposal, &measure(&proposal)).is_err());
}

#[test]
fn baseline_outside_band_and_span_exhaustion_have_no_step() {
    let mut request = fixture();
    request.checkpoint = "changed".into();
    request.anchors[0].probe.logits = vec![-1.0, 1.0];
    let output = readout::propose(&request).unwrap();
    assert_eq!(output.value.status, StepStatus::BaselineOutsideBand);
    assert!(output.value.step.is_none() && output.value.lower.is_none());
    assert_eq!(output.value.line_evaluations, 1);

    let mut request = fixture();
    request.fixed_anchors = vec!["limits".into(), "helps".into()];
    request.direction = None;
    let output = readout::propose(&request).unwrap();
    assert_eq!(output.value.status, StepStatus::NoResolvedGain);
    assert!(output.value.step.is_none());
    assert_eq!(output.value.predicted_gain_nats, Some(0.0));
}
