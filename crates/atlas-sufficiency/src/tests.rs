//! M4 接入测试：闭式参照全部手算（DPI 恒等式、Fano 界、Blackwell LP 可行性），
//! 独立于被测实现。

use crate::sufficiency::*;
use crate::SCHEMA_SUFFICIENCY_REQUEST;

fn binary_channel(matrix: &[f64]) -> ChannelDecl {
    ChannelDecl {
        inputs: vec!["y0".into(), "y1".into()],
        outputs: vec!["x0".into(), "x1".into()],
        matrix: matrix.to_vec(),
    }
}

fn request(mode: &str) -> SufficiencyRequest {
    SufficiencyRequest {
        schema: Some(SCHEMA_SUFFICIENCY_REQUEST.into()),
        id: Some("sufficiency-test".into()),
        mode: mode.into(),
        joint3: None,
        source: None,
        target: None,
        channel: None,
        decision: None,
        lp: None,
        sum_tol: None,
        decision_tol: None,
        tau_steps: None,
    }
}

#[test]
fn dpi_holds_for_identity_chain() {
    // Y → X → R 全同：p[0][0][0] = p[1][1][1] = 0.5。
    let mut req = request("dpi");
    req.joint3 = Some(Joint3Decl {
        y_labels: vec!["0".into(), "1".into()],
        x_labels: vec!["0".into(), "1".into()],
        r_labels: vec!["0".into(), "1".into()],
        p: vec![0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
    });
    req.sum_tol = Some(1e-12);
    req.decision_tol = Some(1e-9);
    let reading = evaluate_dpi(&req).unwrap();
    assert_eq!(reading.verdict, "holds");
    let ln2 = std::f64::consts::LN_2;
    assert!((reading.quantities.mi_source - ln2).abs() < 1e-12);
    assert!((reading.quantities.mi_readout - ln2).abs() < 1e-12);
    assert!(reading.loss.abs() < 1e-12);
    assert!(reading.quantities.markov_gap.abs() < 1e-12);
    assert!(reading.identity_residual < 1e-12);
}

#[test]
fn dpi_is_contradicted_when_readout_depends_on_source_through_x() {
    // X 与 Y 独立，R = Y：链 Y→X→R 不成立。
    let mut req = request("dpi");
    req.joint3 = Some(Joint3Decl {
        y_labels: vec!["0".into(), "1".into()],
        x_labels: vec!["0".into(), "1".into()],
        r_labels: vec!["0".into(), "1".into()],
        // p[y][x][r]：r = y，x 独立均匀。索引 y*nx*nr + x*nr + r。
        p: vec![0.25, 0.0, 0.25, 0.0, 0.0, 0.25, 0.0, 0.25],
    });
    req.sum_tol = Some(1e-12);
    req.decision_tol = Some(1e-9);
    let reading = evaluate_dpi(&req).unwrap();
    assert_eq!(reading.verdict, "chain_contradicted");
    let ln2 = std::f64::consts::LN_2;
    assert!(reading.quantities.mi_source.abs() < 1e-12);
    assert!((reading.quantities.mi_readout - ln2).abs() < 1e-12);
    assert!((reading.quantities.markov_gap - ln2).abs() < 1e-12);
    let witness = reading.witness.expect("必须给出见证");
    assert!((witness.residual - 0.25).abs() < 1e-12);
}

#[test]
fn fano_bound_for_independent_channel_is_one_half() {
    // |𝒴| = 4，X 与 Y 独立（信道每行都是均匀分布），均匀先验。
    // I = 0；H(Y) = ln4；Fano 下界 = (ln4 − 0 − ln2)/ln4 = 1/2；贝叶斯误差 = 3/4。
    let mut req = request("fano");
    req.channel = Some(ChannelDecl {
        inputs: vec!["y0".into(), "y1".into(), "y2".into(), "y3".into()],
        outputs: vec!["x0".into(), "x1".into(), "x2".into(), "x3".into()],
        matrix: vec![
            0.25, 0.25, 0.25, 0.25,
            0.25, 0.25, 0.25, 0.25,
            0.25, 0.25, 0.25, 0.25,
            0.25, 0.25, 0.25, 0.25,
        ],
    });
    req.decision = Some(DecisionDecl {
        prior: vec![0.25, 0.25, 0.25, 0.25],
        actions: Vec::new(),
        loss: Vec::new(),
    });
    req.sum_tol = Some(1e-12);
    let reading = evaluate_fano(&req).unwrap();
    assert_eq!(reading.status, "ready");
    assert!(reading.mutual_information.abs() < 1e-12);
    assert!((reading.bayes_error - 0.75).abs() < 1e-12);
    assert!((reading.fano_lower_bound.unwrap() - 0.5).abs() < 1e-12);
    assert_eq!(reading.fano_vacuous, Some(false));
}

#[test]
fn fano_bound_for_bsc_is_vacuous_in_the_weakened_form() {
    // BSC(0.1)，均匀先验：I = ln2 − H_b(0.1)，贝叶斯误差 = 0.1。
    let mut req = request("fano");
    req.channel = Some(binary_channel(&[0.9, 0.1, 0.1, 0.9]));
    req.decision = Some(DecisionDecl {
        prior: vec![0.5, 0.5],
        actions: Vec::new(),
        loss: Vec::new(),
    });
    req.sum_tol = Some(1e-12);
    let reading = evaluate_fano(&req).unwrap();
    let h_b = -0.1f64 * 0.1f64.ln() - 0.9f64 * 0.9f64.ln();
    let expected = std::f64::consts::LN_2 - h_b;
    assert!((reading.mutual_information - expected).abs() < 1e-12);
    assert!((reading.bayes_error - 0.1).abs() < 1e-12);
    assert_eq!(reading.fano_vacuous, Some(true));
}

#[test]
fn blackwell_dominates_constant_channel_with_uniform_kernel() {
    // P = 恒等（2×2），Q = 常值 [0.5,0.5]：K = [0.5,0.5; 0.5,0.5] 可行。
    let mut req = request("blackwell");
    req.source = Some(binary_channel(&[1.0, 0.0, 0.0, 1.0]));
    req.target = Some(binary_channel(&[0.5, 0.5, 0.5, 0.5]));
    req.sum_tol = Some(1e-12);
    req.lp = Some(LpSettingsDecl {
        zero: 1e-9,
        pivot_floor: 1e-12,
        max_pivots: 1000,
    });
    let reading = evaluate_blackwell(&req).unwrap();
    assert_eq!(reading.status, "ready");
    assert!(reading.dominated);
    let kernel = reading.kernel.expect("支配必须给出核");
    assert_eq!(kernel.len(), 2);
    for row in &kernel {
        assert!((row[0] - 0.5).abs() < 1e-9);
        assert!((row[1] - 0.5).abs() < 1e-9);
    }
    assert!(reading.residual.unwrap() < 1e-8);
}

#[test]
fn blackwell_rejects_constant_to_identity_with_farkas() {
    // P = 常值 [0.5,0.5]，Q = 恒等：不存在行随机核把 P 变成 Q。
    let mut req = request("blackwell");
    req.source = Some(binary_channel(&[0.5, 0.5, 0.5, 0.5]));
    req.target = Some(binary_channel(&[1.0, 0.0, 0.0, 1.0]));
    req.sum_tol = Some(1e-12);
    req.lp = Some(LpSettingsDecl {
        zero: 1e-9,
        pivot_floor: 1e-12,
        max_pivots: 1000,
    });
    let reading = evaluate_blackwell(&req).unwrap();
    assert_eq!(reading.status, "ready");
    assert!(!reading.dominated);
    let farkas = reading.farkas.expect("不可行必须给出 Farkas 向量");
    assert!(farkas.min_column_slack >= -1e-9);
    assert!(farkas.product < -1e-9);
}

#[test]
fn le_cam_deficiency_is_zero_when_exact_dominance_holds() {
    let mut req = request("blackwell");
    req.source = Some(binary_channel(&[1.0, 0.0, 0.0, 1.0]));
    req.target = Some(binary_channel(&[0.5, 0.5, 0.5, 0.5]));
    req.sum_tol = Some(1e-12);
    req.lp = Some(LpSettingsDecl {
        zero: 1e-9,
        pivot_floor: 1e-12,
        max_pivots: 1000,
    });
    req.tau_steps = Some(8);
    let reading = evaluate_blackwell(&req).unwrap();
    let le_cam = reading.le_cam.expect("声明了 tau_steps 就必须给出区间");
    assert!(le_cam.lower_exclusive.abs() < 1e-9);
    assert!(le_cam.upper_inclusive.abs() < 1e-9);
    assert!(le_cam.verified_max_tv.unwrap_or(1.0) < 1e-9);
}

#[test]
fn missing_distribution_is_reported_not_invented() {
    let mut req = request("dpi");
    req.sum_tol = Some(1e-12);
    req.decision_tol = Some(1e-9);
    // 没有 joint3 ⇒ missing。
    match evaluate_dpi(&req) {
        Err(SufficiencyError::Missing(reason)) => {
            assert!(reason.contains("joint3_missing"), "{reason}")
        }
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}
