//! X8 接入测试：probe 的闭式参照全部手算（logit-lens 线性读数、KL 非负、
//! 可逆仿射精确恢复、奇异 Gram 报错、收敛阈值、缺校准状态），独立于被测实现。
//!
//! 另加 serde 往返与三个 operation 求值器的诚实边界测试。

use crate::layerwise_prediction as x8;

fn approx(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
}

#[test]
fn logit_lens_is_declared_linear_readout() {
    let h = [1.0, 2.0];
    let u = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let b = [0.0, 0.0, 1.0];
    assert_eq!(x8::logit_lens(&h, &u, &b).unwrap(), vec![1.0, 2.0, 4.0]);
}

#[test]
fn final_distribution_has_zero_kl_and_full_top1_agreement() {
    let z = vec![vec![2.0, 0.0, 1.0], vec![0.0, 3.0, -1.0]];
    let m = x8::layer_metrics(&z, &z, 4).unwrap();
    approx(m.mean_kl, 0.0, 1e-15);
    approx(m.top1_agreement, 1.0, 1e-15);
    assert_eq!(m.layer, 4);
}

#[test]
fn kl_is_nonnegative_for_distinct_distributions() {
    let p = x8::softmax(&[1.0, 0.0]).unwrap();
    let q = x8::softmax(&[0.0, 1.0]).unwrap();
    assert!(x8::kl(&p, &q).unwrap() > 0.0);
    approx(x8::kl(&p, &p).unwrap(), 0.0, 1e-15);
}

#[test]
fn tuned_lens_recovers_an_invertible_linear_map() {
    let h = vec![
        vec![1.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 1.0],
        vec![-1.0, 2.0],
    ];
    let wt = [[2.0, -1.0], [0.5, 3.0]];
    let bt = [0.1, -0.2];
    let z: Vec<Vec<f64>> = h
        .iter()
        .map(|r| {
            vec![
                r[0] * wt[0][0] + r[1] * wt[1][0] + bt[0],
                r[0] * wt[0][1] + r[1] * wt[1][1] + bt[1],
            ]
        })
        .collect();
    let lens = x8::fit_affine(&h, &z, 0.0).unwrap();
    for (row, target) in h.iter().zip(&z) {
        let pred = x8::apply_affine(&lens, row).unwrap();
        approx(pred[0], target[0], 1e-10);
        approx(pred[1], target[1], 1e-10);
    }
}

#[test]
fn singular_fit_returns_error_not_zero_lens() {
    let h = vec![vec![1.0, 1.0], vec![2.0, 2.0]];
    let z = vec![vec![1.0], vec![2.0]];
    assert!(x8::fit_affine(&h, &z, 0.0).is_err());
}

#[test]
fn convergence_uses_declared_thresholds() {
    let ms = vec![
        x8::LayerMetrics { layer: 0, mean_kl: 1.0, top1_agreement: 0.5, n: 10 },
        x8::LayerMetrics { layer: 1, mean_kl: 0.4, top1_agreement: 0.9, n: 10 },
        x8::LayerMetrics { layer: 2, mean_kl: 0.1, top1_agreement: 0.9, n: 10 },
    ];
    assert_eq!(x8::convergence_layer(&ms, 0.5, 0.9).unwrap(), Some(1));
    assert_eq!(x8::convergence_layer(&ms, 0.01, 0.99).unwrap(), None);
}

#[test]
fn tuned_lens_needs_a_declared_calibration_split() {
    match x8::tuned_status(true, true, true, false) {
        x8::Status::NeedsBackend { missing, already_computed, .. } => {
            assert!(missing.contains("calibration"));
            assert!(already_computed.contains("logit-lens"));
        }
        _ => panic!("expected needs_backend"),
    }
}

#[test]
fn contract_is_read_only_and_separates_lenses() {
    assert_eq!(x8::KIND, "atlas.layerwise_prediction/1");
    assert_eq!(x8::KIND_REQUEST, "atlas.layerwise_prediction_request/1");
    assert_eq!(x8::OPERATIONS.len(), 3);
    assert!(x8::NON_AUTHORITIES.iter().any(|s| s.contains("causal")));
    assert!(x8::NON_AUTHORITIES.iter().any(|s| s.contains("belief")));
    assert!(x8::NON_AUTHORITIES.iter().any(|s| s.contains("real_evidence")));
    assert!(x8::NON_AUTHORITIES
        .iter()
        .any(|s| s.contains("final-output uncertainty")));
    assert!(x8::NON_AUTHORITIES
        .iter()
        .any(|s| s.contains("representation geometry")));
}

// ---------------------------------------------------------------------------
// serde 往返
// ---------------------------------------------------------------------------

#[test]
fn request_and_reading_round_trip_through_json() {
    let request = x8::LayerwisePredictionRequest {
        schema: Some(x8::KIND_REQUEST.into()),
        model_ref: Some("fixture-model".into()),
        unembedding: Some(x8::Unembedding {
            matrix_ref: "U".into(),
            bias_ref: "b".into(),
            vocab_ref: "V".into(),
            matrix: vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]],
            bias: vec![0.0, 0.0, 1.0],
        }),
        sites: Some(vec![x8::Site {
            layer_ref: "layer0".into(),
            norm: x8::Norm::Identity,
            hidden: vec![vec![1.0, 2.0]],
        }]),
        final_reference: Some(x8::FinalReference {
            logits_ref: Some("final".into()),
            distribution_ref: None,
            logits: vec![vec![1.0, 2.0, 4.0]],
        }),
        ..Default::default()
    };
    let json = serde_json::to_value(&request).unwrap();
    let back: x8::LayerwisePredictionRequest = serde_json::from_value(json).unwrap();
    assert_eq!(request, back);

    let reading = x8::evaluate_logit_lens(&back).unwrap();
    let json = serde_json::to_value(&reading).unwrap();
    let back: x8::Reading = serde_json::from_value(json).unwrap();
    assert_eq!(reading, back);
}

// ---------------------------------------------------------------------------
// operation 求值器
// ---------------------------------------------------------------------------

fn unembedding() -> x8::Unembedding {
    x8::Unembedding {
        matrix_ref: "U".into(),
        bias_ref: "b".into(),
        vocab_ref: "V".into(),
        matrix: vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]],
        bias: vec![0.0, 0.0, 1.0],
    }
}

#[test]
fn logit_lens_operation_matches_closed_form() {
    let request = x8::LayerwisePredictionRequest {
        unembedding: Some(unembedding()),
        sites: Some(vec![x8::Site {
            layer_ref: "layer0".into(),
            norm: x8::Norm::Identity,
            hidden: vec![vec![1.0, 2.0]],
        }]),
        final_reference: Some(x8::FinalReference {
            logits_ref: Some("final".into()),
            distribution_ref: None,
            logits: vec![vec![1.0, 2.0, 4.0]],
        }),
        ..Default::default()
    };
    let reading = x8::evaluate_logit_lens(&request).unwrap();
    assert_eq!(reading.status, x8::Status::Ready, "{reading:#?}");
    assert_eq!(reading.quantity, "logit_lens");
    match reading.value {
        Some(x8::Payload::Scalar(kl)) => approx(kl, 0.0, 1e-15),
        other => panic!("expected scalar KL, got {other:?}"),
    }
    let layers = reading.layers.expect("per-layer metrics");
    approx(layers[0].mean_kl, 0.0, 1e-15);
    approx(layers[0].top1_agreement, 1.0, 1e-15);
}

#[test]
fn logit_lens_without_final_reference_is_undetermined() {
    let request = x8::LayerwisePredictionRequest {
        unembedding: Some(unembedding()),
        sites: Some(vec![x8::Site {
            layer_ref: "layer0".into(),
            norm: x8::Norm::Identity,
            hidden: vec![vec![1.0, 2.0]],
        }]),
        ..Default::default()
    };
    let reading = x8::evaluate_logit_lens(&request).unwrap();
    assert_eq!(reading.status, x8::Status::Undetermined, "{reading:#?}");
    assert_eq!(reading.reference, x8::Reference::Missing);
    assert!(reading.value.is_none());
    assert!(reading
        .reason
        .expect("reason")
        .contains("final_reference_missing"));
}

#[test]
fn tuned_lens_operation_recovers_invertible_map() {
    let h = vec![
        vec![1.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 1.0],
        vec![-1.0, 2.0],
    ];
    let wt = [[2.0, -1.0], [0.5, 3.0]];
    let bt = [0.1, -0.2];
    let z: Vec<Vec<f64>> = h
        .iter()
        .map(|r| {
            vec![
                r[0] * wt[0][0] + r[1] * wt[1][0] + bt[0],
                r[0] * wt[0][1] + r[1] * wt[1][1] + bt[1],
            ]
        })
        .collect();
    let request = x8::LayerwisePredictionRequest {
        calibration: Some(x8::Calibration {
            cal: x8::Split {
                rows_ref: "cal".into(),
                hidden: h.clone(),
                logits: z.clone(),
            },
            eval: x8::Split {
                rows_ref: "eval".into(),
                hidden: h.clone(),
                logits: z.clone(),
            },
            split_rule: "declared".into(),
            ridge: 0.0,
        }),
        ..Default::default()
    };
    let reading = x8::evaluate_tuned_lens(&request).unwrap();
    assert_eq!(reading.status, x8::Status::Ready, "{reading:#?}");
    assert_eq!(reading.quantity, "tuned_lens");
    let affine = reading.affine.expect("affine lens");
    for (row, target) in h.iter().zip(&z) {
        let pred = x8::apply_affine(&affine, row).unwrap();
        approx(pred[0], target[0], 1e-10);
        approx(pred[1], target[1], 1e-10);
    }
    approx(reading.layers.as_ref().unwrap()[0].mean_kl, 0.0, 1e-10);
}

#[test]
fn tuned_lens_without_calibration_split_is_backend_required() {
    let request = x8::LayerwisePredictionRequest {
        unembedding: Some(unembedding()),
        sites: Some(vec![x8::Site {
            layer_ref: "layer0".into(),
            norm: x8::Norm::Identity,
            hidden: vec![vec![1.0, 2.0]],
        }]),
        ..Default::default()
    };
    match x8::evaluate_tuned_lens(&request) {
        Err(x8::LayerwisePredictionError::NeedsBackend(reason)) => {
            assert!(reason.contains("calibration_split_missing"), "{reason}")
        }
        other => panic!("expected needs_backend, got {other:?}"),
    }
}

#[test]
fn convergence_operation_uses_declared_thresholds() {
    let metrics = vec![
        x8::LayerMetrics { layer: 0, mean_kl: 1.0, top1_agreement: 0.5, n: 10 },
        x8::LayerMetrics { layer: 1, mean_kl: 0.4, top1_agreement: 0.9, n: 10 },
        x8::LayerMetrics { layer: 2, mean_kl: 0.1, top1_agreement: 0.9, n: 10 },
    ];
    let request = x8::LayerwisePredictionRequest {
        layer_metrics: Some(metrics),
        thresholds: Some(x8::Thresholds { tau_kl: 0.5, tau_top1: 0.9 }),
        ..Default::default()
    };
    let reading = x8::evaluate_convergence(&request).unwrap();
    assert_eq!(reading.status, x8::Status::Ready, "{reading:#?}");
    assert_eq!(reading.earliest_layer, Some(1));
}

#[test]
fn convergence_without_a_qualifying_layer_is_undetermined() {
    let metrics = vec![
        x8::LayerMetrics { layer: 0, mean_kl: 1.0, top1_agreement: 0.5, n: 10 },
        x8::LayerMetrics { layer: 1, mean_kl: 0.4, top1_agreement: 0.9, n: 10 },
    ];
    let request = x8::LayerwisePredictionRequest {
        layer_metrics: Some(metrics),
        thresholds: Some(x8::Thresholds { tau_kl: 0.01, tau_top1: 0.99 }),
        ..Default::default()
    };
    let reading = x8::evaluate_convergence(&request).unwrap();
    assert_eq!(reading.status, x8::Status::Undetermined, "{reading:#?}");
    assert_eq!(reading.earliest_layer, None);
    assert!(reading
        .no_layer_reason
        .expect("no_layer_reason")
        .contains("no layer"));
}

#[test]
fn declared_provenance_is_echoed_without_upgrading_authority() {
    let request = x8::LayerwisePredictionRequest {
        unembedding: Some(unembedding()),
        sites: Some(vec![x8::Site {
            layer_ref: "layer0".into(),
            norm: x8::Norm::Identity,
            hidden: vec![vec![1.0, 2.0]],
        }]),
        final_reference: Some(x8::FinalReference {
            logits_ref: None,
            distribution_ref: None,
            logits: vec![vec![1.0, 2.0, 4.0]],
        }),
        provenance: Some(x8::Provenance {
            source: "external_executor".into(),
            seed: Some(20261108),
            synthetic_only: false,
        }),
        ..Default::default()
    };
    let reading = x8::evaluate_logit_lens(&request).unwrap();
    assert!(reading.provenance.contains("declared-non-synthetic"), "{}", reading.provenance);
    assert!(reading.provenance.contains("source=external_executor"));
    assert!(reading.provenance.contains("seed=20261108"));
    assert!(reading.provenance.contains("synthetic_only=false"));
    // 无论如何回显，本 crate 都不升级为 real_evidence。
    assert!(!reading.provenance.contains("real_evidence"));
}

#[test]
fn bootstrap_request_does_not_fabricate_a_ci() {
    let request = x8::LayerwisePredictionRequest {
        unembedding: Some(unembedding()),
        sites: Some(vec![x8::Site {
            layer_ref: "layer0".into(),
            norm: x8::Norm::Identity,
            hidden: vec![vec![1.0, 2.0]],
        }]),
        final_reference: Some(x8::FinalReference {
            logits_ref: None,
            distribution_ref: None,
            logits: vec![vec![1.0, 2.0, 4.0]],
        }),
        bootstrap: Some(x8::Bootstrap { draws: 200, seed: 20261108 }),
        ..Default::default()
    };
    let reading = x8::evaluate_logit_lens(&request).unwrap();
    assert_eq!(reading.status, x8::Status::Ready, "{reading:#?}");
    assert_eq!(reading.uncertainty, x8::Uncertainty::Undetermined);
    assert!(reading
        .reason
        .expect("reason")
        .contains("bootstrap_ci_not_implemented"));
}

// ---------------------------------------------------------------------------
// 公式单一实现：KL 经公式库登记行 `kl` 求值（P0-B / W90）
// ---------------------------------------------------------------------------

/// 公式 `kl` 的实参装配：与登记行形参顺序 `(p, q, floor)` 一一对应。
fn kl_formula_args(p: &[f64], q: &[f64], floor: f64) -> [atlas_formula::Value; 3] {
    [
        atlas_formula::Value::Vector(p.to_vec()),
        atlas_formula::Value::Vector(q.to_vec()),
        atlas_formula::Value::Scalar(floor),
    ]
}

/// 独立 oracle：手写 KL 归约，只作差分参照（生产路径没有这份算式）。
fn kl_oracle(p: &[f64], q: &[f64]) -> f64 {
    p.iter()
        .zip(q)
        .filter(|(a, _)| **a > 0.0)
        .map(|(a, b)| a * (a / b).ln())
        .sum()
}

/// 生产路径**真的**经公式求值：登记行把两侧质量 clamp 到 `[floor, 1.0]`，手写同式不会。
///
/// 质量 > 1 时公式给 clamp 后的数（`1.0 * ln(1.0/0.5)`），手写给 `2.0 * ln(2.0/0.5)`；
/// 生产路径拒绝域外输入。三条读数都可复算，差别本身就是「delegate 了没有」的证据。
#[test]
fn kl_delegates_to_the_formula_row_which_would_clamp_mass_above_one() {
    let (p, q) = (&[2.0, 0.0][..], &[0.5, 0.5][..]);
    let clamped = atlas_compute::eval_finite_scalar("kl", &kl_formula_args(p, q, 1e-300))
        .expect("formula kl evaluates");
    // 比值两端 clamp：分子 2.0 → 1.0、分母保持 0.5 ⇒ 1/0.5 = 2；外侧乘子仍是原 p=2.0。
    approx(clamped, 2.0 * (1.0f64 / 0.5).ln(), 1e-15);
    let naive = kl_oracle(p, q);
    approx(naive, 2.0 * (2.0f64 / 0.5).ln(), 1e-15);
    assert!(clamped < naive, "clamped {clamped} vs naive {naive}");
    let error = x8::kl(p, q).expect_err("mass above 1 must be rejected, not clamped");
    assert!(error.contains("mass above 1"), "{error}");
}

/// 生产路径的读数与公式库的直接求值**逐位相同**（同一条求和顺序、同一个 floor 口径）。
#[test]
fn kl_matches_the_formula_library_bit_for_bit() {
    let n = 257usize;
    let mut p = Vec::with_capacity(n);
    let mut q = Vec::with_capacity(n);
    for k in 0..n {
        let a = ((k * 37 % 101) + 1) as f64 / 101.0 * 0.9;
        p.push(a);
        q.push(a * (1.0 + ((k * 13 % 7) as f64) / 1e6));
    }
    let library = atlas_compute::eval_finite_scalar("kl", &kl_formula_args(&p, &q, 1e-300))
        .expect("formula kl evaluates");
    let got = x8::kl(&p, &q).expect("kl evaluates");
    assert_eq!(got.to_bits(), library.to_bits(), "prod {got:?} vs library {library:?}");
    approx(got, kl_oracle(&p, &q), 1e-12);

    // floor 口径的判别用例：`q_i` 低于 floor 时公式把分母抬到 floor（手写同式不会）。
    // 这是「真经公式库」与「手写同式」在这条登记行上的可观测差别。
    let (pb, qb) = (&[1.0, 0.0][..], &[1e-305, 1.0][..]);
    let library_b = atlas_compute::eval_finite_scalar("kl", &kl_formula_args(pb, qb, 1e-300))
        .expect("formula kl evaluates");
    let got_b = x8::kl(pb, qb).expect("kl evaluates");
    assert_eq!(got_b.to_bits(), library_b.to_bits(), "prod {got_b:?} vs library {library_b:?}");
    let naive_b = kl_oracle(pb, qb);
    assert!(
        naive_b > got_b,
        "naive {naive_b} should exceed the floored reading {got_b}"
    );
}

/// `p_i = 0` 的项：手写口径直接跳过；公式口径靠 `floor` 把 `0 * log(0/0)` 归零。
///
/// 负控：`floor = 0.0` 时公式因子母为 0 失败——`floor` 是承重的口径参数，不是装饰。
#[test]
fn kl_zero_mass_terms_use_the_declared_floor_not_nan() {
    let (p, q) = (&[0.0, 1.0, 0.0][..], &[0.0, 1.0, 0.5][..]);
    let got = x8::kl(p, q).expect("zero-mass terms are in domain");
    assert_eq!(got.to_bits(), 0.0f64.to_bits(), "signed zero must be normalized: {got:?}");
    let error = atlas_compute::eval_finite_scalar("kl", &kl_formula_args(p, q, 0.0))
        .expect_err("floor 0 makes 0/0 undefined");
    assert!(format!("{error}").contains("分母为 0"), "{error}");
}

/// 登记表只声明公式真正产出的量，且登记行的形参顺序与生产调用的实参顺序一致。
#[test]
fn formula_bindings_name_the_kl_row_and_its_parameter_order() {
    let bindings = x8::formula_bindings();
    assert_eq!(
        bindings["formula_bindings"]["kl_divergence"],
        serde_json::json!("kl")
    );
    let library = atlas_formula::library();
    let row = library.get("kl").expect("formula `kl` must be registered");
    assert_eq!(row.formula.name, "kl");
    let params: Vec<&str> = row
        .formula
        .params
        .iter()
        .map(|param| param.name.as_str())
        .collect();
    assert_eq!(params, ["p", "q", "floor"]);
}
