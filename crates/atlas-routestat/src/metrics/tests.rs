use atlas_formula::library;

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

#[test]
fn load_cv_reads_the_registered_clamped_formula_not_a_handwritten_copy() {
    // 结构性判据（不是数值相等）：每层直方图的 CV 必须恰好经公式库求值一次。
    // 手写同式（数值可以完全相同）不会留下求值记录，本测试因此必红。
    reset_load_cv_eval_count();
    let report = report(&snapshot(
        "formula",
        vec![layer(0, 4, vec![1.0; 4]), layer(1, 3, vec![2.0, 1.0, 3.0])],
    ))
    .unwrap();
    assert_eq!(load_cv_eval_count(), 2, "两层直方图必须各经公式库求值一次");
    assert_eq!(
        LOAD_CV_FORMULA, "moe_load_cv_clamped",
        "生产口径必须是已登记的 clamped 变体"
    );
    assert!(report.per_layer.iter().all(|metrics| metrics.load_cv.is_some()));
}

#[test]
fn load_cv_equals_the_library_formula_for_every_uniform_expert_count() {
    // 同式核对 + clamp guard：E=2..64 的完全均衡负载上，生产读数与公式库 clamped
    // 式逐位相等且恰为 0；严格式（无 clamp）在实测的 8 个 E 上因负 radicand 无定义。
    let mut strict_undefined = Vec::new();
    for e in 2..=64usize {
        let metrics = report(&snapshot("a", vec![layer(0, e, vec![1.0; e])]))
            .unwrap()
            .per_layer[0]
            .clone();
        let cv = metrics.load_cv.expect("直方图路径必须给出 CV");
        assert!(
            cv.is_finite(),
            "E={e} 均衡负载的 CV 必须有限；clamp guard 丢失会得 NaN"
        );
        assert!(
            cv.abs() < 1e-7,
            "E={e} 均衡负载的 CV 浮点 residue 必须远小于 1（实测上界 1.5e-8）"
        );

        let shares = vec![1.0 / e as f64; e];
        let expected = match library().eval(
            LOAD_CV_FORMULA,
            &[Value::Vector(shares.clone()), Value::Scalar(e as f64)],
        ) {
            Some(Ok(Value::Scalar(value))) => value,
            _ => panic!("E={e} 的 clamped 登记式必须可求值"),
        };
        assert_eq!(cv, expected, "E={e} 的生产读数必须与公式库同式");

        match library().eval(
            "moe_load_cv",
            &[Value::Vector(shares), Value::Scalar(e as f64)],
        ) {
            Some(Ok(Value::Scalar(value))) if value.is_finite() => {}
            _ => strict_undefined.push(e),
        }
    }
    // 非均匀负载的同式核对：偏斜分布在生产读数与公式库之间也必须逐位相等。
    for usage in [
        vec![9.0, 1.0, 0.0, 0.0],
        vec![1.0, 2.0, 3.0, 4.0, 0.0],
        vec![5.0, 5.0, 5.0, 1.0],
    ] {
        let n = usage.len();
        let total: f64 = usage.iter().sum();
        let shares: Vec<f64> = usage.iter().map(|value| value / total).collect();
        let metrics = report(&snapshot("a", vec![layer(0, n, usage)]))
            .unwrap()
            .per_layer[0]
            .clone();
        let cv = metrics.load_cv.expect("直方图路径必须给出 CV");
        let expected = match library().eval(
            LOAD_CV_FORMULA,
            &[Value::Vector(shares), Value::Scalar(n as f64)],
        ) {
            Some(Ok(Value::Scalar(value))) => value,
            _ => panic!("n={n} 的 clamped 登记式必须可求值"),
        };
        assert_eq!(cv, expected, "n={n} 的非均匀负载读数必须与公式库同式");
    }

    // 实测集合随求值器求和顺序而定（本机为 17/21/23/25/27/29/34/35/37/39/41/42/44/47/48/52/53/54/55/58/59/60/62），
    // 至少必须非空且含登记文档点名的 E=17：严格式在均衡负载上确实无定义，选它不可接受。
    assert!(
        !strict_undefined.is_empty() && strict_undefined.contains(&17),
        "严格式 moe_load_cv 无 clamp：均衡负载在 {strict_undefined:?} 上给出负 radicand 被 sqrt 拒绝"
    );
}

#[test]
fn load_cv_eval_failure_propagates_nan_not_zero() {
    // 口径 guard：公式求值失败必须传播 NaN，不得折成 0（与 entropy_nats 的 NaN 放行同一条）。
    // 生产输入经 normalize 校验为有限，此路径是防御性的；锁住的是「失败不折叠」。
    assert!(load_cv(&[f64::INFINITY, 1.0], 2.0).is_nan());
    assert!(!load_cv(&[0.5, 0.5], 2.0).is_nan());
}

#[test]
fn histogram_readings_equal_the_registered_formulas() {
    // 差分 oracle：直方图路径的每个读数都与库中同 id 登记式逐值对照（容差 1e-12）。
    // 生产路径经 `atlas_compute::eval_finite_scalar` 取值，本测试独立复算同一登记式。
    let floor = Value::Scalar(f64::from_bits(1));
    let expect = |name: &str, args: &[Value]| match library().eval(name, args) {
        Some(Ok(Value::Scalar(value))) => value,
        other => panic!("{name} 必须可求值：{other:?}"),
    };
    let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
    for usage in [
        vec![1.0; 4],
        vec![9.0, 1.0, 0.0, 0.0],
        vec![2.0, 1.0, 3.0],
        vec![1.0, 2.0, 3.0, 4.0, 0.0],
    ] {
        let n = usage.len();
        let total: f64 = usage.iter().sum();
        let shares: Vec<f64> = usage.iter().map(|value| value / total).collect();
        let metrics = report(&snapshot("f", vec![layer(0, n, usage)]))
            .unwrap()
            .per_layer[0]
            .clone();
        assert_eq!(
            metrics.dead_experts.expect("直方图路径必须给出死专家数") as f64,
            expect("moe_dead_experts", &[Value::Vector(shares.clone())]),
            "n={n} 的死专家数必须与 moe_dead_experts 登记式一致"
        );
        assert!(
            close(
                metrics.dead_fraction.expect("直方图路径必须给出死专家占比"),
                expect("moe_dead_fraction", &[Value::Vector(shares.clone())])
            ),
            "n={n} 的死专家占比必须与 moe_dead_fraction 登记式一致"
        );
        assert!(
            close(
                metrics.effective_experts.expect("直方图路径必须给出有效专家数"),
                expect(
                    "moe_effective_experts",
                    &[Value::Vector(shares.clone()), floor.clone()]
                )
            ),
            "n={n} 的有效专家数必须与 moe_effective_experts 登记式一致"
        );
        assert!(
            close(
                metrics.max_share.expect("直方图路径必须给出最大占比"),
                expect("moe_max_share", &[Value::Vector(shares.clone())])
            ),
            "n={n} 的最大占比必须与 moe_max_share 登记式一致"
        );
        assert!(
            close(
                metrics.min_share.expect("直方图路径必须给出最小占比"),
                expect("moe_min_share", &[Value::Vector(shares.clone())])
            ),
            "n={n} 的最小占比必须与 moe_min_share 登记式一致"
        );
        assert!(
            close(
                metrics.usage_entropy_nats.expect("直方图路径必须给出熵"),
                expect("entropy", &[Value::Vector(shares.clone()), floor.clone()])
            ),
            "n={n} 的使用熵必须与 entropy 登记式一致"
        );
        if n > 1 {
            assert!(
                close(
                    metrics.usage_entropy_norm.expect("直方图路径必须给出归一化熵"),
                    expect(
                        "moe_entropy_norm",
                        &[
                            Value::Vector(shares.clone()),
                            Value::Scalar(n as f64),
                            floor.clone()
                        ]
                    )
                ),
                "n={n} 的归一化熵必须与 moe_entropy_norm 登记式一致"
            );
        }
    }
}

#[test]
fn provenance_binds_every_histogram_readout_to_its_formula() {
    // 绑定表的形状契约：8 个直方图读数逐一登记，值就是库里的 formula_id。
    let provenance = provenance();
    let bindings = provenance
        .get("formula_bindings")
        .and_then(|value| value.as_object())
        .expect("provenance 必须带 formula_bindings");
    for (readout, formula) in [
        ("usage_entropy_nats", "entropy"),
        ("usage_entropy_norm", "moe_entropy_norm"),
        ("effective_experts", "moe_effective_experts"),
        ("dead_experts", "moe_dead_experts"),
        ("dead_fraction", "moe_dead_fraction"),
        ("load_cv", "moe_load_cv_clamped"),
        ("max_share", "moe_max_share"),
        ("min_share", "moe_min_share"),
    ] {
        assert_eq!(
            bindings.get(readout).and_then(|value| value.as_str()),
            Some(formula),
            "读数 {readout} 必须绑定到 {formula}"
        );
    }
    assert_eq!(bindings.len(), 8, "直方图读数共 8 个");
}

#[test]
fn evaluate_report_is_the_public_entry() {
    // 入口名契约：evaluate_* 是 assembly invoke 臂调用的公开入口，读数与 report 同一实现。
    let snapshot = snapshot("a", vec![layer(0, 4, vec![1.0; 4])]);
    let entry = evaluate_report(&snapshot).unwrap();
    let direct = report(&snapshot).unwrap();
    assert_eq!(entry.n_layers, direct.n_layers);
    assert_eq!(entry.per_layer[0].load_cv, direct.per_layer[0].load_cv);
    assert_eq!(entry.status, direct.status);
}
