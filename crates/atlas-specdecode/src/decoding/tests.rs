use super::*;

fn reading(id: &str, accepted: Vec<bool>) -> AcceptanceReading {
    AcceptanceReading {
        schema: "atlas.acceptance_reading/1".into(),
        request_id: id.into(),
        draft_len: accepted.len() as u32,
        accepted,
        target_logprobs: None,
    }
}

#[test]
fn acceptance_profile_aggregates_positions() {
    let profile = evaluate_acceptance(&[
        reading("r1", vec![true, true, false]),
        reading("r2", vec![true, false, false]),
    ])
    .unwrap();
    assert_eq!(profile.n_requests, 2);
    assert!((profile.overall_acceptance - 3.0 / 6.0).abs() < 1e-12);
    assert_eq!(profile.per_position_acceptance.len(), 3);
    assert!((profile.per_position_acceptance[0] - 1.0).abs() < 1e-12);
    assert!((profile.mean_accepted_per_request - 1.5).abs() < 1e-12);
    assert!(profile.mean_first_reject_depth.is_some());
}

#[test]
fn all_accepted_has_no_reject_depth() {
    let profile = evaluate_acceptance(&[reading("r1", vec![true, true])]).unwrap();
    assert_eq!(profile.overall_acceptance, 1.0);
    assert!(profile.mean_first_reject_depth.is_none());
}

#[test]
fn mismatched_draft_len_is_rejected() {
    let mut a = reading("r1", vec![true]);
    let mut b = reading("r2", vec![true, true]);
    a.draft_len = 1;
    b.draft_len = 2;
    assert!(evaluate_acceptance(&[a, b]).is_err());
}

#[test]
fn empty_readings_are_rejected() {
    assert!(evaluate_acceptance(&[]).is_err());
}

#[test]
fn draft_divergence_aggregates() {
    let divergence = evaluate_draft_divergence(&DraftDivergenceReading {
        schema: "atlas.draft_divergence_reading/1".into(),
        divergences: vec![0.1, 0.3, 0.2],
        unit: "tv".into(),
    })
    .unwrap();
    assert!((divergence.mean_divergence - 0.2).abs() < 1e-12);
    assert!((divergence.max_divergence - 0.3).abs() < 1e-12);
    assert_eq!(divergence.unit, "tv");
}

#[test]
fn negative_divergence_is_rejected() {
    assert!(evaluate_draft_divergence(&DraftDivergenceReading {
        schema: "atlas.draft_divergence_reading/1".into(),
        divergences: vec![-0.1],
        unit: "tv".into(),
    })
    .is_err());
}

#[test]
fn window_impact_detects_monotonicity() {
    let impact = evaluate_window_impact(&[
        WindowImpactReading { schema: "atlas.window_impact/1".into(), window: 256, acceptance: 0.7, n_samples: 10 },
        WindowImpactReading { schema: "atlas.window_impact/1".into(), window: 512, acceptance: 0.8, n_samples: 10 },
        WindowImpactReading { schema: "atlas.window_impact/1".into(), window: 1024, acceptance: 0.75, n_samples: 10 },
    ])
    .unwrap();
    assert_eq!(impact.monotone_nondecreasing, Some(false));
}

#[test]
fn window_impact_acceptance_out_of_range_is_rejected() {
    assert!(evaluate_window_impact(&[WindowImpactReading {
        schema: "atlas.window_impact/1".into(),
        window: 512,
        acceptance: 1.5,
        n_samples: 10,
    }])
    .is_err());
}
