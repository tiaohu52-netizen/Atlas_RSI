use super::*;
use crate::schema::RouteUsageSummary;

fn layer(id: u32, n: usize, usage: Vec<f64>) -> RouteLayerInput {
    RouteLayerInput {
        layer: id,
        n_experts: n,
        n_tokens: None,
        assignments: None,
        usage: Some(usage),
        summary: None,
    }
}

fn snapshot(run: &str, layers: Vec<RouteLayerInput>) -> RouteSnapshot {
    RouteSnapshot::new("toy", run, layers)
}

#[test]
fn uniform_usage_is_maximally_healthy() {
    let report = report(&snapshot("a", vec![layer(0, 4, vec![1.0; 4])])).unwrap();
    let metrics = &report.per_layer[0];
    assert_eq!(metrics.source, MetricsSource::Histogram);
    assert!((metrics.usage_entropy_nats.unwrap() - 4.0_f64.ln()).abs() < 1e-12);
    assert!((metrics.usage_entropy_norm.unwrap() - 1.0).abs() < 1e-12);
    assert!((metrics.effective_experts.unwrap() - 4.0).abs() < 1e-12);
    assert_eq!(metrics.dead_experts, Some(0));
    assert!((metrics.load_cv.unwrap()).abs() < 1e-12);
    assert!((metrics.max_share.unwrap() - 0.25).abs() < 1e-12);
    assert_eq!(report.status, ReportStatus::Complete);
    assert_eq!(report.worst_layer, Some(0));
    assert_eq!(report.total_dead_experts, Some(0));
}

#[test]
fn one_hot_usage_has_one_effective_expert() {
    let report = report(&snapshot("a", vec![layer(0, 4, vec![2.0, 0.0, 0.0, 0.0])])).unwrap();
    let metrics = &report.per_layer[0];
    assert!((metrics.usage_entropy_nats.unwrap()).abs() < 1e-12);
    assert!((metrics.usage_entropy_norm.unwrap()).abs() < 1e-12);
    assert!((metrics.effective_experts.unwrap() - 1.0).abs() < 1e-12);
    assert_eq!(metrics.dead_experts, Some(3));
    assert!((metrics.dead_fraction.unwrap() - 0.75).abs() < 1e-12);
    assert!((metrics.load_cv.unwrap() - 3.0_f64.sqrt()).abs() < 1e-12);
    assert_eq!(metrics.max_share, Some(1.0));
    assert_eq!(metrics.min_share, Some(0.0));
}

#[test]
fn single_expert_layer_is_well_defined() {
    let report = report(&snapshot("a", vec![layer(0, 1, vec![3.0])])).unwrap();
    let metrics = &report.per_layer[0];
    assert!((metrics.usage_entropy_norm.unwrap()).abs() < 1e-12);
    assert!((metrics.effective_experts.unwrap() - 1.0).abs() < 1e-12);
    assert_eq!(metrics.dead_experts, Some(0));
    assert!((metrics.load_cv.unwrap()).abs() < 1e-12);
}

#[test]
fn invalid_histograms_are_rejected() {
    let bad = snapshot("a", vec![layer(0, 2, vec![-1.0, 2.0])]);
    assert!(matches!(report(&bad), Err(RouteError::NegativeUsage { .. })));

    let zero = snapshot("a", vec![layer(0, 2, vec![0.0, 0.0])]);
    assert!(matches!(report(&zero), Err(RouteError::ZeroUsage { .. })));

    let wrong_len = snapshot("a", vec![layer(0, 3, vec![1.0, 1.0])]);
    assert!(matches!(report(&wrong_len), Err(RouteError::HistogramLength { .. })));

    let nan = snapshot("a", vec![layer(0, 2, vec![f64::NAN, 1.0])]);
    assert!(matches!(report(&nan), Err(RouteError::NonFiniteUsage { .. })));
}

#[test]
fn js_divergence_known_values() {
    let disjoint = js_divergence(&[1.0, 0.0], &[0.0, 1.0]).unwrap();
    assert!((disjoint - 2.0_f64.ln()).abs() < 1e-12);
    let identical = js_divergence(&[0.5, 0.5], &[1.0, 1.0]).unwrap();
    assert!(identical.abs() < 1e-12);
    assert!(matches!(
        js_divergence(&[1.0, 0.0], &[1.0, 0.0, 0.0]),
        Err(RouteError::JsLengthMismatch { .. })
    ));
}

#[test]
fn js_is_permutation_invariant() {
    let p = [0.5, 0.3, 0.2, 0.0];
    let q = [0.2, 0.4, 0.4, 0.0];
    let perm = [1usize, 0, 2, 3];
    let permuted = |src: &[f64]| -> Vec<f64> { perm.iter().map(|index| src[*index]).collect() };
    let base = js_divergence(&p, &q).unwrap();
    let after = js_divergence(&permuted(&p), &permuted(&q)).unwrap();
    assert!((base - after).abs() < 1e-15);
}

#[test]
fn summary_only_input_is_explicitly_partial() {
    let summary = RouteUsageSummary {
        usage_entropy_norm: Some(0.9258),
        usage_entropy_nats: None,
        dead_experts: Some(0),
        min_freq_expert: Some(0.0001),
        max_freq_expert: Some(0.42),
    };
    let input = RouteLayerInput {
        layer: 8,
        n_experts: 64,
        n_tokens: None,
        assignments: None,
        usage: None,
        summary: Some(summary),
    };
    let report = report(&snapshot("a", vec![input])).unwrap();
    let metrics = &report.per_layer[0];
    assert_eq!(metrics.source, MetricsSource::Summary);
    let expected = (0.9258 * 64.0_f64.ln()).exp();
    assert!((metrics.effective_experts.unwrap() - expected).abs() < 1e-9);
    assert!(metrics.missing.iter().any(|item| item == "usage_histogram"));
    assert!(metrics.missing.iter().any(|item| item == "load_cv"));
    assert_eq!(metrics.load_cv, None);
    assert_eq!(report.status, ReportStatus::Partial);
}

#[test]
fn summary_entropy_out_of_range_or_exec_dead_experts_is_rejected() {
    let bad_norm = RouteLayerInput {
        layer: 0,
        n_experts: 8,
        n_tokens: None,
        assignments: None,
        usage: None,
        summary: Some(RouteUsageSummary {
            usage_entropy_norm: Some(1.5),
            ..Default::default()
        }),
    };
    assert!(matches!(
        report(&snapshot("a", vec![bad_norm])),
        Err(RouteError::EntropyNormOutOfRange { .. })
    ));

    let bad_dead = RouteLayerInput {
        layer: 0,
        n_experts: 8,
        n_tokens: None,
        assignments: None,
        usage: None,
        summary: Some(RouteUsageSummary {
            usage_entropy_norm: Some(0.9),
            dead_experts: Some(9),
            ..Default::default()
        }),
    };
    assert!(matches!(
        report(&snapshot("a", vec![bad_dead])),
        Err(RouteError::DeadExpertsOutOfRange { .. })
    ));
}

#[test]
fn absent_layer_makes_report_partial_without_fake_totals() {
    let absent = RouteLayerInput {
        layer: 1,
        n_experts: 4,
        n_tokens: None,
        assignments: None,
        usage: None,
        summary: None,
    };
    let report = report(&snapshot("a", vec![layer(0, 4, vec![1.0; 4]), absent])).unwrap();
    assert_eq!(report.status, ReportStatus::Partial);
    assert_eq!(report.total_dead_experts, None);
    assert_eq!(report.worst_layer, Some(0));
    assert_eq!(report.per_layer[1].source, MetricsSource::Absent);
    assert!(report.per_layer[1].missing.iter().any(|item| item == "usage_summary"));
}

#[test]
fn compare_identical_runs_needs_declared_threshold() {
    let a = snapshot("a", vec![layer(0, 4, vec![1.0; 4])]);
    let b = snapshot("b", vec![layer(0, 4, vec![2.0; 4])]);
    let same = compare(&a, &b, Some(1e-9)).unwrap();
    assert_eq!(same.comparable_layers, 1);
    assert!(same.mean_js.unwrap().abs() < 1e-12);
    assert_eq!(same.verdict, CompareVerdict::Same);

    let undetermined = compare(&a, &b, None).unwrap();
    assert_eq!(undetermined.verdict, CompareVerdict::Undetermined);
    assert_eq!(undetermined.verdict_reason, "no_threshold_declared");
}

#[test]
fn compare_reports_drift_against_declared_threshold() {
    let a = snapshot("a", vec![layer(0, 4, vec![1.0; 4])]);
    let b = snapshot("b", vec![layer(0, 4, vec![9.0, 1.0, 0.0, 0.0])]);
    let result = compare(&a, &b, Some(0.01)).unwrap();
    assert_eq!(result.verdict, CompareVerdict::Drifted);
    assert!(result.mean_js.unwrap() > 0.01);
}

#[test]
fn compare_skips_incomparable_layers_with_reasons() {
    let a = snapshot(
        "a",
        vec![layer(0, 4, vec![1.0; 4]), layer(1, 4, vec![1.0; 4])],
    );
    let b = snapshot(
        "b",
        vec![layer(0, 8, vec![1.0; 8]), layer(2, 4, vec![1.0; 4])],
    );
    let result = compare(&a, &b, Some(0.1)).unwrap();
    assert_eq!(result.comparable_layers, 0);
    assert_eq!(result.verdict, CompareVerdict::Undetermined);
    assert_eq!(result.verdict_reason, "no_comparable_layers");
    let reasons: Vec<&str> = result
        .skipped_layers
        .iter()
        .map(|item| item.reason.as_str())
        .collect();
    assert!(reasons.iter().any(|reason| reason.starts_with("n_experts_mismatch")));
    assert!(reasons.contains(&"missing_in_run_b"));
    assert!(reasons.contains(&"missing_in_run_a"));
}

#[test]
fn duplicate_layers_and_empty_snapshots_are_rejected() {
    let duplicate = snapshot("a", vec![layer(0, 4, vec![1.0; 4]), layer(0, 4, vec![1.0; 4])]);
    assert!(matches!(report(&duplicate), Err(RouteError::DuplicateLayer { .. })));

    let empty = snapshot("a", Vec::new());
    assert_eq!(report(&empty), Err(RouteError::EmptySnapshot));
}

#[test]
fn negative_threshold_is_rejected() {
    let a = snapshot("a", vec![layer(0, 2, vec![1.0, 1.0])]);
    let b = snapshot("b", vec![layer(0, 2, vec![1.0, 1.0])]);
    assert!(matches!(
        compare(&a, &b, Some(-1.0)),
        Err(RouteError::InvalidThreshold(_))
    ));
}
