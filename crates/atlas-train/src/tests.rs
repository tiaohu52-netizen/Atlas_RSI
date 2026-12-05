use crate::receipt::digest_json;
use crate::*;
use serde_json::{json, Value};

fn supplied<T>(value: T) -> MeasuredInput<T> {
    MeasuredInput::supplied(value)
}

fn pair(id: &str, baseline: f64, arm: f64) -> PairedObservation {
    PairedObservation {
        id: id.into(),
        baseline: supplied(baseline),
        arm: supplied(arm),
    }
}

fn sample_request() -> PairedSampleSizeRequest {
    PairedSampleSizeRequest {
        sd_pair: Some(supplied(1.0)),
        sd_chapter: None,
        mde: 0.5,
        alpha: 0.05,
        power: 0.8,
        estimator: SampleSizeEstimator::NormalApproximationPaired,
        alternative: Alternative::TwoSided,
    }
}

fn scalar(formula: &str, args: &[f64]) -> f64 {
    let values = args.iter().copied().map(atlas_formula::Value::Scalar).collect::<Vec<_>>();
    atlas_compute::eval_scalar(formula, &values).expect("formula evaluates")
}

fn approx(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() <= tolerance, "actual={actual}, expected={expected}");
}

#[test]
fn paired_sample_size_matches_known_truth_and_never_defaults_variance() {
    let result = evaluate_paired_sample_size(&sample_request());
    assert_eq!(result.status, TrainState::Ready);
    assert_eq!(result.n_pairs, Some(32));
    approx(result.continuous_n.unwrap(), 31.395518937396353, 1e-7);
    assert_eq!(result.sd_pair_derivation.as_deref(), Some("measured_sd_pair"));
    assert!(result.receipt.formulas.iter().any(|name| name == "train_paired_sample_size"));

    let mut request = sample_request();
    request.sd_pair = None;
    request.sd_chapter = Some(supplied(1.0 / 2.0f64.sqrt()));
    let result = evaluate_paired_sample_size(&request);
    assert_eq!(result.status, TrainState::Ready);
    assert_eq!(result.n_pairs, Some(32));
    approx(result.sd_pair_used.unwrap(), 1.0, 1e-12);
    assert_eq!(result.sd_pair_derivation.as_deref(), Some("sd_chapter_times_sqrt_2"));
    assert!(result.receipt.formulas.iter().any(|name| name == "train_sd_pair_from_sd_chapter"));

    let mut request = sample_request();
    request.sd_pair = None;
    let result = evaluate_paired_sample_size(&request);
    assert_eq!(result.status, TrainState::Missing);
    assert_eq!(result.n_pairs, None);
    assert!(result.reason.unwrap().contains("no variance default"));

    let mut request = sample_request();
    request.sd_pair = None;
    request.sd_chapter = Some(MeasuredInput {
        value: None, source: None, backend: Some("bonsai-worker".into()),
    });
    let result = evaluate_paired_sample_size(&request);
    assert_eq!(result.status, TrainState::NeedsBackend);
    assert_eq!(result.n_pairs, None);

    let mut request = sample_request();
    request.sd_chapter = Some(supplied(1.0));
    assert_eq!(evaluate_paired_sample_size(&request).status, TrainState::Undetermined);
}

#[test]
fn chapter_effects_match_known_truth_and_retain_missing_chapters() {
    let request = ChapterEffectsRequest {
        chapters: vec![pair("a", 1.0, 2.0), pair("b", 2.0, 4.0), pair("c", 3.0, 6.0)],
        estimator: EffectEstimator::PairedCohensDz,
        unit: "nll".into(),
    };
    let result = evaluate_chapter_effects(&request);
    assert_eq!(result.status, TrainState::Ready);
    assert_eq!(result.n_observed, 3);
    approx(result.mean_delta.unwrap(), 2.0, 1e-12);
    approx(result.variance_delta.unwrap(), 1.0, 1e-12);
    approx(result.sd_delta.unwrap(), 1.0, 1e-12);
    approx(result.effect_size.unwrap(), 2.0, 1e-12);

    let mut partial = request.clone();
    partial.chapters[2].arm = MeasuredInput::missing();
    let result = evaluate_chapter_effects(&partial);
    assert_eq!(result.status, TrainState::Undetermined);
    assert_eq!(result.n_observed, 2);
    assert_eq!(result.n_missing, 1);
    approx(result.mean_delta.unwrap(), 1.5, 1e-12);
    approx(result.variance_delta.unwrap(), 0.5, 1e-12);
    assert_eq!(result.chapters[2].status, TrainState::Missing);

    let mut single = request;
    single.chapters.truncate(1);
    let result = evaluate_chapter_effects(&single);
    assert_eq!(result.status, TrainState::Undetermined);
    approx(result.mean_delta.unwrap(), 1.0, 1e-12);
    assert!(result.variance_delta.is_none());
    assert!(result.effect_size.is_none());
}

#[test]
fn paired_inference_is_deterministic_and_has_known_degenerate_truth() {
    let request = PairedInferenceRequest {
        observations: vec![pair("a", 1.0, 1.0), pair("b", 2.0, 2.0), pair("c", 3.0, 3.0)],
        confidence_level: 0.95,
        bootstrap_resamples: 128,
        permutations: 128,
        seed: 42,
        estimator: PairedInferenceEstimator::MeanDifference,
    };
    let first = evaluate_paired_inference(&request);
    let second = evaluate_paired_inference(&request);
    assert_eq!(first, second);
    assert_eq!(first.status, TrainState::Ready);
    assert_eq!(first.bootstrap_ci.as_ref().unwrap().lower, 0.0);
    assert_eq!(first.bootstrap_ci.as_ref().unwrap().upper, 0.0);
    assert_eq!(first.permutation_p_value, Some(1.0));

    let mut varied = request.clone();
    varied.observations = vec![pair("a", 1.0, 2.0), pair("b", 2.0, 4.0), pair("c", 3.0, 6.0), pair("d", 4.0, 8.0)];
    let first = evaluate_paired_inference(&varied);
    let second = evaluate_paired_inference(&varied);
    assert_eq!(first, second);
    assert!(first.permutation_p_value.unwrap() > 0.0);
    assert!(first.permutation_p_value.unwrap() <= 1.0);

    varied.observations[3].arm = MeasuredInput::missing();
    let partial = evaluate_paired_inference(&varied);
    assert_eq!(partial.status, TrainState::Undetermined);
    assert_eq!(partial.n_observed, 3);
    assert_eq!(partial.n_missing, 1);
    assert_eq!(partial.gaps[0].id, "d");
}

#[test]
fn derived_metrics_reuse_formulas_and_preserve_independent_states() {
    let request = MeasurementsRequest {
        baseline_nll: supplied(2.0),
        arm_nll: supplied(3.0),
        positions: supplied(1000),
        seconds: supplied(2.0),
        windows: supplied(4),
        baseline_gradient: supplied(vec![3.0, 4.0]),
        arm_gradient: supplied(vec![0.0, 2.0]),
    };
    let result = evaluate_measurements(&request);
    assert_eq!(result.status, TrainState::Ready);
    approx(result.nll_delta.value.unwrap(), 1.0, 1e-12);
    approx(result.nll_relative_delta.value.unwrap(), 0.5, 1e-12);
    approx(result.throughput_positions_per_second.value.unwrap(), 500.0, 1e-12);
    approx(result.seconds_per_window.value.unwrap(), 0.5, 1e-12);
    approx(result.gradient_cosine.value.unwrap(), 0.8, 1e-12);
    approx(result.gradient_norm_ratio.value.unwrap(), 2.5, 1e-12);

    let mut zero = request.clone();
    zero.baseline_nll = supplied(0.0);
    let result = evaluate_measurements(&zero);
    assert_eq!(result.nll_delta.status, TrainState::Ready);
    assert_eq!(result.nll_relative_delta.status, TrainState::Undetermined);

    let mut gaps = request;
    gaps.baseline_nll = MeasuredInput::missing();
    gaps.seconds = MeasuredInput { value: None, source: None, backend: Some("timer".into()) };
    gaps.baseline_gradient = MeasuredInput::missing();
    let result = evaluate_measurements(&gaps);
    assert_eq!(result.nll_delta.status, TrainState::Missing);
    assert_eq!(result.nll_relative_delta.status, TrainState::Missing);
    assert_eq!(result.throughput_positions_per_second.status, TrainState::NeedsBackend);
    assert_eq!(result.seconds_per_window.status, TrainState::NeedsBackend);
    assert_eq!(result.gradient_cosine.status, TrainState::Missing);
    assert_eq!(result.gradient_norm_ratio.status, TrainState::Missing);
}

#[test]
fn direction_map_owns_raw_matrix_means_and_cosines() {
    let request = DirectionMapRequest {
        groups: vec![
            DirectionGroup {
                id: "g1".into(),
                human: MatrixInput::inline(supplied(vec![vec![1.0, 0.0], vec![1.0, 0.0]])),
                wrong: MatrixInput::inline(supplied(vec![vec![2.0, 1.0], vec![2.0, 1.0]])),
            },
            DirectionGroup {
                id: "g2".into(),
                human: MatrixInput::inline(supplied(vec![vec![0.0, 0.0], vec![0.0, 0.0]])),
                wrong: MatrixInput::inline(supplied(vec![vec![1.0, -1.0], vec![1.0, -1.0]])),
            },
        ],
        estimator: DirectionEstimator::MeanWrongMinusHuman,
        unit: "state_delta".into(),
    };
    let result = evaluate_direction_map(&request);
    assert_eq!(result.status, TrainState::Ready);
    assert_eq!(result.n_observed, 2);
    assert_eq!(result.mean_human_wrong_direction.unwrap(), vec![1.0, 0.0]);
    approx(result.pairwise_cosine_mean.unwrap(), 0.0, 1e-12);
    approx(result.pairwise_cosine_min.unwrap(), 0.0, 1e-12);
    approx(result.alignments[0].value.unwrap(), 1.0 / 2.0f64.sqrt(), 1e-12);
    approx(result.alignments[1].value.unwrap(), 1.0 / 2.0f64.sqrt(), 1e-12);

    let mut partial = request;
    partial.groups[1].wrong = MatrixInput::inline(MeasuredInput::missing());
    let result = evaluate_direction_map(&partial);
    assert_eq!(result.status, TrainState::Undetermined);
    assert_eq!(result.n_observed, 1);
    assert_eq!(result.n_missing, 1);
    assert!(result.pairwise_cosine_mean.is_none());
}

#[test]
fn direction_map_reads_file_backed_f32_and_validates_declared_size() {
    let base = std::env::var_os("ATLAS_WORK")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join(format!("atlas-train-direction-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir_all(&base).unwrap();
    let human_path = base.join("human.f32");
    let wrong_path = base.join("wrong.f32");
    let write_f32 = |path: &std::path::Path, values: &[f32]| {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(path, bytes).unwrap();
    };
    write_f32(&human_path, &[1.0, 0.0, 1.0, 0.0]);
    write_f32(&wrong_path, &[2.0, 1.0, 2.0, 1.0]);
    let matrix = |path: &std::path::Path| MatrixInput {
        value: None,
        path: Some(path.display().to_string()),
        shape: Some([2, 2]),
        dtype: Some(RawMatrixDtype::F32),
        source: None,
        backend: None,
    };
    let request = DirectionMapRequest {
        groups: vec![
            DirectionGroup { id: "g1".into(), human: matrix(&human_path), wrong: matrix(&wrong_path) },
            DirectionGroup { id: "g2".into(), human: matrix(&human_path), wrong: matrix(&wrong_path) },
        ],
        estimator: DirectionEstimator::MeanWrongMinusHuman,
        unit: "state_delta".into(),
    };
    let result = evaluate_direction_map(&request);
    assert_eq!(result.status, TrainState::Ready);
    assert_eq!(result.mean_human_wrong_direction.unwrap(), vec![1.0, 1.0]);
    assert!(result.directions[0].human_source.as_ref().unwrap().digest.as_deref().unwrap().starts_with("sha256:"));
    assert!(result.receipt.input_sources.iter().all(|source| source.digest.is_some()));

    std::fs::write(&wrong_path, vec![0u8; 4]).unwrap();
    let result = evaluate_direction_map(&request);
    assert_eq!(result.status, TrainState::Undetermined);
    assert_eq!(result.n_observed, 0);
    assert!(result.directions[0].reason.as_ref().unwrap().contains("bytes"));
    std::fs::remove_dir_all(base).unwrap();
}

#[test]
fn training_formulas_have_known_truth_values() {
    approx(scalar("train_paired_sample_size", &[1.0, 0.5, 1.959963984540054, 0.8416212335729143]), 31.395518937396353, 1e-7);
    approx(scalar("train_sd_pair_from_sd_chapter", &[0.5]), 0.5 * 2.0f64.sqrt(), 1e-12);
    let mean = atlas_compute::eval_scalar("train_mean", &[atlas_formula::Value::Vector(vec![1.0, 2.0, 3.0])]).unwrap();
    approx(mean, 2.0, 1e-12);
    approx(scalar("train_variance_from_centered_ss", &[2.0, 3.0, 1.0]), 1.0, 1e-12);
    approx(scalar("train_effect_size", &[2.0, 1.0]), 2.0, 1e-12);
    approx(scalar("train_nll_delta", &[2.0, 3.0]), 1.0, 1e-12);
    approx(scalar("train_nll_relative_delta", &[2.0, 3.0]), 0.5, 1e-12);
    approx(scalar("train_positions", &[8192.0, 6.0]), 49152.0, 1e-12);
    approx(scalar("train_throughput", &[1000.0, 2.0]), 500.0, 1e-12);
    approx(scalar("train_seconds_per_window", &[2.0, 4.0]), 0.5, 1e-12);
    approx(scalar("train_share", &[1.0, 4.0]), 0.25, 1e-12);

    let direction = atlas_compute::eval_vector(
        "train_mean_direction",
        &[
            atlas_formula::Value::Matrix { rows: 2, cols: 2, data: vec![1.0, 0.0, 1.0, 0.0] },
            atlas_formula::Value::Matrix { rows: 2, cols: 2, data: vec![2.0, 1.0, 2.0, 1.0] },
        ],
    ).unwrap();
    assert_eq!(direction, vec![1.0, 1.0]);
    let mean = atlas_compute::eval_vector(
        "train_mean_direction_matrix",
        &[atlas_formula::Value::Matrix { rows: 2, cols: 2, data: vec![1.0, 1.0, 1.0, -1.0] }],
    ).unwrap();
    assert_eq!(mean, vec![1.0, 0.0]);
}

#[test]
fn receipts_bind_request_and_result_digests_for_replay() {
    let request = sample_request();
    let first = evaluate_paired_sample_size(&request);
    let second = evaluate_paired_sample_size(&request);
    assert_eq!(first.receipt.request_digest, second.receipt.request_digest);
    assert_eq!(first.receipt.result_digest, second.receipt.result_digest);
    let mut value = serde_json::to_value(&first).unwrap();
    value.as_object_mut().unwrap().remove("receipt");
    assert_eq!(first.receipt.result_digest, digest_json(&value));

    let mut changed = request;
    changed.mde = 0.25;
    let third = evaluate_paired_sample_size(&changed);
    assert_ne!(first.receipt.request_digest, third.receipt.request_digest);
    assert_ne!(first.receipt.result_digest, third.receipt.result_digest);
}

#[test]
fn schemas_round_trip_and_execute_api_dispatches_public_operations() {
    for kind in schema::SCHEMA_KINDS {
        let schema = schema::schema_of(kind).expect("schema is registered");
        assert!(schema.is_object());
        let id = schema::SCHEMA_IDS.iter().find(|(name, _)| *name == kind).unwrap().1;
        assert_eq!(schema::kind_of_schema(id), Some(kind));
    }
    let request = serde_json::to_value(sample_request()).unwrap();
    let planned = execute("plan", request).unwrap();
    assert_eq!(planned["n_pairs"], 32);
    let status = execute("status", Value::Null).unwrap();
    assert!(status["operations"].as_array().unwrap().iter().any(|operation| operation == "train.direction_map"));
    assert!(matches!(execute("promote", json!({})), Err(TrainError::NeedsBackend(_))));
    assert!(matches!(execute("unknown", json!({})), Err(TrainError::UnknownOperation(_))));
}


#[test]
fn benchmark_derives_positions_rates_and_phase_shares() {
    let request = BenchmarkRequest {
        train_ctx: supplied(8192),
        windows: supplied(6),
        active_tokens: supplied(24576),
        backward_s: supplied(52.27380346506834),
        wall_s: supplied(56.078001549933106),
        kl_s: supplied(0.0),
        update_s: supplied(0.0),
        grad_norm: supplied(0.00017814142651123322),
        loss: supplied(-0.003585031334296218),
    };
    let result = evaluate_benchmark(&request);
    assert_eq!(result.status, TrainState::Ready);
    assert_eq!(result.positions.value, Some(49152.0));
    approx(result.throughput_positions_per_second.value.unwrap(), 49152.0 / 52.27380346506834, 1e-9);
    approx(result.seconds_per_window.value.unwrap(), 52.27380346506834 / 6.0, 1e-12);
    approx(result.active_fraction.value.unwrap(), 0.5, 1e-12);
    approx(result.backward_share.value.unwrap(), 52.27380346506834 / 56.078001549933106, 1e-12);

    let mut missing = request;
    missing.windows = MeasuredInput::missing();
    let result = evaluate_benchmark(&missing);
    assert_eq!(result.positions.status, TrainState::Missing);
    assert_eq!(result.throughput_positions_per_second.status, TrainState::Missing);
    assert_eq!(result.seconds_per_window.status, TrainState::Missing);
}


#[test]
fn direction_ranking_and_selection_are_atlas_owned() {
    let request = RankDirectionsRequest {
        items: vec![
            DirectionRankInput { id: "ch3".into(), value: supplied(0.7) },
            DirectionRankInput { id: "ch1".into(), value: supplied(0.4) },
            DirectionRankInput { id: "ch2".into(), value: supplied(0.9) },
        ],
        select: Some(2),
        split_half: Some(true),
    };
    let result = rank_directions(&request);
    assert_eq!(result.status, TrainState::Ready);
    assert_eq!(result.ranking.iter().map(|item| item.id.as_str()).collect::<Vec<_>>(), vec!["ch2", "ch3", "ch1"]);
    assert_eq!(result.selected, vec!["ch2", "ch3"]);
    assert_eq!(result.top_half, vec!["ch2"]);
    assert_eq!(result.bottom_half, vec!["ch3", "ch1"]);

    let mut missing = request;
    missing.items[1].value = MeasuredInput::missing();
    let result = rank_directions(&missing);
    assert_eq!(result.status, TrainState::Missing);
    assert!(result.ranking.is_empty());
}


#[test]
fn validation_nll_is_token_weighted_and_retains_gaps() {
    let request = NllRequest {
        cases: vec![
            NllCase { id: "a".into(), nll: supplied(2.0), tokens: supplied(1) },
            NllCase { id: "b".into(), nll: supplied(4.0), tokens: supplied(3) },
        ],
    };
    let result = evaluate_nll(&request);
    assert_eq!(result.status, TrainState::Ready);
    assert_eq!(result.total_tokens, 4);
    approx(result.weighted_mean_nll.unwrap(), 3.5, 1e-12);

    let mut partial = request;
    partial.cases[1].nll = MeasuredInput::missing();
    let result = evaluate_nll(&partial);
    assert_eq!(result.status, TrainState::Undetermined);
    assert_eq!(result.n_observed, 1);
    assert_eq!(result.n_missing, 1);
    approx(result.weighted_mean_nll.unwrap(), 2.0, 1e-12);
}

#[test]
fn formula_bindings_resolve_to_declared_status_formulas() {
    let bindings = crate::formula_bindings();
    let declared = crate::status().formulas;
    let table = bindings["formula_bindings"].as_object().expect("bindings is an object");
    assert!(!table.is_empty());
    for (quantity, formula) in table {
        let formula = formula.as_str().expect("formula id is a string");
        assert!(
            declared.iter().any(|name| name == formula),
            "{quantity} -> {formula} is not a declared train formula"
        );
    }
}
