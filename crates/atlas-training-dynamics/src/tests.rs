//! X4 闭式对照测试：全部手算锚点，独立于被测实现（移植自 probe/tests/closed_form.rs）。

use crate::training_dynamics::*;

fn approx(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
}

#[test]
fn gd_boundary_is_marginal_not_stable() {
    assert_eq!(gd_verdict(1.9), "stable");
    assert_eq!(gd_verdict(2.0), "marginal");
    assert_eq!(gd_verdict(2.05), "unstable");
    assert_eq!(gd_verdict(0.5), "stable");
    assert_eq!(gd_verdict(3.0), "unstable");
}

#[test]
fn loss_increase_count_is_descriptive_only() {
    assert_eq!(loss_increase_count(&[1.0, 0.5, 0.7, 0.9, 0.8]), Some(2));
    assert_eq!(loss_increase_count(&[1.0]), None);
    assert_eq!(loss_increase_count(&[]), None);
}

#[test]
fn grok_lag_recovers_planted_lag() {
    // train 在步 40 记住；test 在步 177 泛化（与 sim/grok_lag.py 同 fixture）。
    let train: Vec<f64> = (0..240).map(|t| (t as f64 / 40.0).min(1.0)).collect();
    let test: Vec<f64> = (0..240)
        .map(|t| 0.10 + 0.90 * (((t as f64 - 150.0) / 30.0).max(0.0).min(1.0)))
        .collect();
    let r = grok_lag(&train, Some(&test), 0.99, 0.90);
    assert_eq!(r.meta.status, Status::Ready);
    assert_eq!(r.t_train, Some(40));
    assert_eq!(r.t_test, Some(177));
    assert_eq!(r.lag, Some(137));
}

#[test]
fn grok_missing_test_is_missing() {
    let train = vec![0.0, 0.5, 1.0];
    let r = grok_lag(&train, None, 0.99, 0.9);
    assert_eq!(r.meta.status, Status::Missing);
    assert_eq!(r.lag, None);
}

#[test]
fn grok_never_generalizes_is_undetermined_not_zero() {
    let train = vec![0.0, 1.0, 1.0];
    let test = vec![0.1, 0.1, 0.1];
    let r = grok_lag(&train, Some(&test), 0.99, 0.9);
    assert_eq!(r.meta.status, Status::Undetermined);
    assert_eq!(r.lag, None); // 不是 0，也不是无穷
    assert_eq!(r.t_train, Some(1));
    assert_eq!(r.t_test, None);
}

#[test]
fn grok_grid_mismatch_is_incomparable() {
    let train = vec![0.0, 1.0, 1.0];
    let test = vec![0.1, 1.0];
    let r = grok_lag(&train, Some(&test), 0.99, 0.9);
    assert_eq!(r.meta.status, Status::Incomparable);
}

fn etf_class_means(k: usize, d: usize) -> Vec<Vec<f64>> {
    // 中心化 one-hot，归一化，补齐到 d ⇒ 精确 regular simplex。
    let mut rows = Vec::new();
    let norm = ((k as f64 - 1.0) / k as f64).sqrt();
    for c in 0..k {
        let mut row = vec![0.0; d];
        for j in 0..k {
            let e = if j == c { 1.0 } else { 0.0 } - 1.0 / k as f64;
            row[j] = e / norm;
        }
        rows.push(row);
    }
    rows
}

#[test]
fn collapse_exact_etf_is_machine_precision() {
    let means = etf_class_means(4, 8);
    let r = collapse(&means, 0.0); // 类内散布为零
    assert_eq!(r.meta.status, Status::Ready);
    approx(r.nc1_trace_ratio.unwrap(), 0.0, 1e-15);
    assert!(r.nc2_err.unwrap() < 1e-12, "nc2_err={}", r.nc2_err.unwrap());
    assert!(r.max_cos_dev.unwrap() < 1e-12);
}

#[test]
fn collapse_nc1_ratio() {
    let means = etf_class_means(4, 8);
    let r0 = collapse(&means, 0.0);
    // 类内 trace 加倍 ⇒ trace-ratio 代理加倍（类间固定）。
    let r1 = collapse(&means, 0.1);
    let r2 = collapse(&means, 0.2);
    approx(
        r2.nc1_trace_ratio.unwrap(),
        2.0 * r1.nc1_trace_ratio.unwrap(),
        1e-12,
    );
    assert!(r1.nc1_trace_ratio.unwrap() > r0.nc1_trace_ratio.unwrap());
}

#[test]
fn collapse_dim_too_small_is_undetermined() {
    let means = vec![
        vec![1.0, 0.0],
        vec![-1.0, 0.0],
        vec![0.0, 1.0],
        vec![0.0, -1.0],
    ];
    let r = collapse(&means, 0.0);
    assert_eq!(r.meta.status, Status::Undetermined);
    assert!(r.nc2_err.is_none());
}

#[test]
fn collapse_coincident_means_is_undetermined() {
    let means = vec![vec![1.0, 2.0], vec![1.0, 2.0], vec![1.0, 2.0]];
    let r = collapse(&means, 0.0);
    assert_eq!(r.meta.status, Status::Undetermined); // Sigma_B 退化
}

#[test]
fn stability_track_detects_constructed_hover() {
    // ratio 在 1.0 附近徘徊 ⇒ lambda_max = (2/eta)*ratio，eta=1 ⇒ lambda=2*ratio。
    let lambda: Vec<f64> = (0..40)
        .map(|t| 2.0 * (1.0 + 0.05 * (t as f64 * 0.5).sin()))
        .collect();
    let eta = vec![1.0; 40];
    let r = stability_track(&lambda, &eta, 0.1);
    assert_eq!(r.meta.status, Status::Ready);
    assert!(r.frac_near.unwrap() > 0.9);
    let expected = lambda
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max)
        / 2.0;
    approx(r.max_ratio.unwrap(), expected, 1e-12);
}

#[test]
fn stability_track_loss_only_is_missing() {
    let r = stability_track(&[], &[], 0.1);
    assert_eq!(r.meta.status, Status::Missing);
    assert!(r.frac_above.is_none());
}

#[test]
fn stability_track_eta_mismatch_is_incomparable() {
    let r = stability_track(&[3.0, 3.0], &[1.0], 0.1);
    assert_eq!(r.meta.status, Status::Incomparable);
}

#[test]
fn stability_track_above_threshold() {
    // eta*lambda = 2.2 ⇒ ratio 1.1 > 1+0.05 ⇒ above。
    let r = stability_track(&[2.2], &[1.0], 0.05);
    assert_eq!(r.meta.status, Status::Ready);
    approx(r.frac_above.unwrap(), 1.0, 1e-12);
    approx(r.max_ratio.unwrap(), 1.1, 1e-12);
}

#[test]
fn spectral_summary_missing_and_undeclared() {
    let m = spectral_summary(&[], "fd_power");
    assert_eq!(m.meta.status, Status::Missing);
    let u = spectral_summary(&[1.0, 2.0], "");
    assert_eq!(u.meta.status, Status::Undetermined);
}

#[test]
fn spectral_summary_drift() {
    let r = spectral_summary(&[1.0, 1.5, 3.0], "exact_eig");
    assert_eq!(r.meta.status, Status::Ready);
    approx(r.lambda_top_last.unwrap(), 3.0, 1e-12);
    approx(r.lambda_top_max.unwrap(), 3.0, 1e-12);
    approx(r.drift.unwrap(), 2.0, 1e-12);
    assert!(r.meta.reference.is_none()); // 单次运行 ⇒ 无比较参照
}

// ---------------------------------------------------------------------------
// 请求 / 读数端到端（端口选择 + 三态语义）
// ---------------------------------------------------------------------------

fn request(body: serde_json::Value) -> TrainingDynamicsRequest {
    serde_json::from_value(body).expect("deserialize request")
}

#[test]
fn evaluate_dispatch_preserves_probe_status() {
    // grok_lag：planted lag 恢复。
    let train: Vec<f64> = (0..240).map(|t| (t as f64 / 40.0).min(1.0)).collect();
    let test: Vec<f64> = (0..240)
        .map(|t| 0.10 + 0.90 * (((t as f64 - 150.0) / 30.0).max(0.0).min(1.0)))
        .collect();
    let reading = evaluate_training_dynamics(&request(serde_json::json!({
        "operation": "grok_lag",
        "train": train,
        "test": test,
        "tau_train": 0.99,
        "tau_test": 0.90
    })))
    .unwrap();
    assert_eq!(reading.status, Status::Ready);
    assert_eq!(reading.operation, "grok_lag");
    assert_eq!(reading.lag, Some(137));
    assert_eq!(reading.schema, crate::SCHEMA_TRAINING_DYNAMICS);
    assert!(reading.reference.is_some());

    // test 缺失 ⇒ 读数 status=missing，而不是协议错误。
    let reading = evaluate_training_dynamics(&request(serde_json::json!({
        "operation": "grok_lag",
        "train": [0.0, 1.0],
        "tau_train": 0.99,
        "tau_test": 0.9
    })))
    .unwrap();
    assert_eq!(reading.status, Status::Missing);
    assert!(reading.lag.is_none());
}

#[test]
fn evaluate_unknown_operation_is_undetermined() {
    match evaluate_training_dynamics(&request(serde_json::json!({
        "operation": "not_an_operation"
    }))) {
        Err(TrainingDynamicsError::Undetermined(reason)) => {
            assert!(reason.contains("unknown_operation"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_missing_required_field_is_missing() {
    match evaluate_training_dynamics(&request(serde_json::json!({
        "operation": "grok_lag",
        "tau_train": 0.99,
        "tau_test": 0.9
    }))) {
        Err(TrainingDynamicsError::Missing(reason)) => {
            assert!(reason.contains("train_missing"), "{reason}")
        }
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}
