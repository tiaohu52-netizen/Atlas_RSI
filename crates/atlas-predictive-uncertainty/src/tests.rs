//! X3 接入测试：probe 的 closed_form 闭式对照全部手算（语义熵 / 分解恒等式 / ECE /
//! conformal 覆盖），独立于被测实现；另补四个 operation 求值器的三态语义。
//!
//! 这些测试不读任何 payload、不加载模型、不生成采样、不做蕴含聚类、不产 ensemble 后验。

use crate::predictive_uncertainty::*;

const EPS: f64 = 1e-12;

// ---------------------------------------------------------------------------
// probe 单元测试（lib.rs 的 closed-form 对照）
// ---------------------------------------------------------------------------

#[test]
fn e1_two_meanings_is_ln2() {
    let se = semantic_entropy(&[0.25, 0.25, 0.25, 0.25], &[0, 0, 1, 1]);
    assert!((se - 2.0_f64.ln()).abs() < EPS);
}

#[test]
fn e1_one_meaning_collapses_to_zero() {
    let se = semantic_entropy(&[0.4, 0.3, 0.2, 0.1], &[7, 7, 7, 7]);
    assert!(se.abs() < EPS);
    // surface entropy stays ln4 — semantic != surface.
    assert!((entropy(&[0.25, 0.25, 0.25, 0.25]) - 4.0_f64.ln()).abs() < EPS);
}

#[test]
fn e2_identical_members_zero_epistemic() {
    let p = vec![0.7, 0.2, 0.1];
    let d = decompose(&[p.clone(), p.clone(), p.clone()], &[0.5, 0.3, 0.2]);
    assert!(d.epistemic_mi.abs() < EPS);
    assert!((d.aleatoric - entropy(&p)).abs() < EPS);
}

#[test]
fn e2_onehot_pure_epistemic_ln3() {
    let e = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0], vec![0.0, 0.0, 1.0]];
    let d = decompose(&e, &[1.0 / 3.0; 3]);
    assert!((d.total - 3.0_f64.ln()).abs() < EPS);
    assert!(d.aleatoric.abs() < EPS);
    assert!((d.epistemic_mi - 3.0_f64.ln()).abs() < EPS);
}

#[test]
fn e2_mixture_identity_mi_equals_kl() {
    let e = vec![vec![0.8, 0.1, 0.1], vec![0.1, 0.8, 0.1]];
    let d = decompose(&e, &[0.5, 0.5]);
    assert!((d.pbar[0] - 0.45).abs() < EPS);
    assert!((d.epistemic_mi - d.epistemic_kl).abs() < EPS);
    let closed_total = entropy(&[0.45, 0.45, 0.10]);
    let closed_alea = entropy(&[0.8, 0.1, 0.1]);
    assert!((d.total - closed_total).abs() < EPS);
    assert!((d.aleatoric - closed_alea).abs() < EPS);
    assert!((d.epistemic_mi - (closed_total - closed_alea)).abs() < EPS);
}

#[test]
fn e3_ece_designed_bins_is_015() {
    // bin@0.9 acc0.6 n50, bin@0.4 acc0.4 n50 -> 0.5*0.3 + 0.5*0 = 0.15
    let mut conf = vec![0.9; 50];
    conf.extend(vec![0.4; 50]);
    let mut corr = vec![1.0; 30];
    corr.extend(vec![0.0; 20]);
    corr.extend(vec![1.0; 20]);
    corr.extend(vec![0.0; 30]);
    let e = ece(&conf, &corr, 10);
    assert!((e - 0.15).abs() < 1e-9, "ece={e}");
}

#[test]
fn e4_temperature_preserves_argmax() {
    let z = vec![2.0, 1.0, 0.1, -1.0];
    let a1 = softmax(&z, 1.0);
    let a5 = softmax(&z, 5.0);
    let am = |v: &[f64]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0
    };
    assert_eq!(am(&a1), am(&a5));
}

#[test]
fn e5_conformal_index_and_coverage() {
    let scores: Vec<f64> = (1..=200).map(|i| i as f64 / 201.0).collect();
    let q = conformal_threshold(&scores, 0.1);
    // k=ceil(201*0.9)=181 -> 181st smallest = 181/201
    assert!((q - 181.0 / 201.0).abs() < EPS);
    let cov = conformal_expected_coverage(200, 0.1);
    assert!((cov - 181.0 / 201.0).abs() < EPS);
    assert!(cov >= 0.9);
}

#[test]
fn e5_prediction_set_threshold() {
    let p = vec![0.55, 0.25, 0.12, 0.05, 0.03];
    let set = prediction_set(&p, 0.8639);
    assert_eq!(set, vec![0, 1]);
}

#[test]
fn status_needs_backend_is_honest() {
    assert!(matches!(
        semantic_entropy_status(false, false),
        Status::NeedsBackend { .. }
    ));
    assert_eq!(semantic_entropy_status(true, true), Status::Ready);
}

// ---------------------------------------------------------------------------
// probe 集成测试（tests/closed_form.rs 的公开 API 对照）
// ---------------------------------------------------------------------------

#[test]
fn contract_is_read_only_and_self_contained() {
    assert_eq!(crate::KIND, "atlas.predictive_uncertainty/1");
    assert_eq!(crate::KIND_REQUEST, "atlas.predictive_uncertainty_request/1");
    assert_eq!(crate::OPERATIONS.len(), 4);
    assert_eq!(
        crate::OPERATIONS[0].0,
        "predictive_uncertainty.semantic_entropy"
    );
    assert!(crate::NON_AUTHORITIES.iter().any(|s| s.contains("real_evidence")));
}

#[test]
fn four_tuple_carries_reference_and_uncertainty() {
    let se = semantic_entropy(&[0.35, 0.35, 0.12, 0.08, 0.10], &[0, 0, 1, 1, 2]);
    let closed = -(0.70_f64 * 0.70_f64.ln() + 0.20 * 0.20_f64.ln() + 0.10 * 0.10_f64.ln());
    let r = Reading::synthetic_exact("semantic_entropy", se, closed, "masses 0.7/0.2/0.1");
    assert!((r.value - closed).abs() < EPS);
    assert_eq!(r.unit, "nats");
    assert_eq!(r.uncertainty, Uncertainty::Exact);
    assert!(matches!(r.reference, Reference::ClosedForm(_)));
    assert!(r.provenance.starts_with("synthetic-only"));
    assert_eq!(r.schema, crate::SCHEMA_PREDICTIVE_UNCERTAINTY);
}

#[test]
fn decomposition_matches_numpy_mixture() {
    let e = vec![vec![0.8, 0.1, 0.1], vec![0.1, 0.8, 0.1]];
    let d = decompose(&e, &[0.5, 0.5]);
    // numpy: total 0.948915436, aleatoric 0.639031860, epistemic 0.309883576
    assert!((d.total - 0.9489154358953988).abs() < 1e-9);
    assert!((d.aleatoric - 0.639031859650177).abs() < 1e-9);
    assert!((d.epistemic_mi - 0.3098835762452219).abs() < 1e-9);
    assert!((d.epistemic_mi - d.epistemic_kl).abs() < EPS);
}

#[test]
fn conformal_guarantee_holds() {
    let cov = conformal_expected_coverage(200, 0.1);
    assert!(cov >= 0.9);
    assert!((cov - 181.0 / 201.0).abs() < EPS);
}

// ---------------------------------------------------------------------------
// 四个 operation 求值器的三态语义
// ---------------------------------------------------------------------------

#[test]
fn semantic_entropy_ready_and_honest_states() {
    let request = PredictiveUncertaintyRequest {
        samples: Some(vec![
            Sample { prob: 0.25, cluster_id: Some(0) },
            Sample { prob: 0.25, cluster_id: Some(0) },
            Sample { prob: 0.25, cluster_id: Some(1) },
            Sample { prob: 0.25, cluster_id: Some(1) },
        ]),
        ..PredictiveUncertaintyRequest::default()
    };
    let reading = evaluate_semantic_entropy(&request).unwrap();
    assert_eq!(reading.status, Status::Ready);
    assert!((reading.value - 2.0_f64.ln()).abs() < EPS);
    assert_eq!(reading.unit, "nats");

    // 无采样 ⇒ needs_backend（本组件不生成采样）。
    match evaluate_semantic_entropy(&PredictiveUncertaintyRequest::default()) {
        Err(PredictiveUncertaintyError::NeedsBackend(reason)) => {
            assert!(reason.contains("samples_missing"), "{reason}")
        }
        other => panic!("必须产出 NeedsBackend，得到 {other:?}"),
    }

    // 有采样但无聚类 ⇒ needs_backend（本组件不聚类蕴含）。
    let unclustered = PredictiveUncertaintyRequest {
        samples: Some(vec![Sample { prob: 1.0, cluster_id: None }]),
        ..PredictiveUncertaintyRequest::default()
    };
    match evaluate_semantic_entropy(&unclustered) {
        Err(PredictiveUncertaintyError::NeedsBackend(reason)) => {
            assert!(reason.contains("entailment_clustering_missing"), "{reason}")
        }
        other => panic!("必须产出 NeedsBackend，得到 {other:?}"),
    }
}

#[test]
fn decompose_ready_and_weight_normalization() {
    let request = PredictiveUncertaintyRequest {
        ensemble: Some(vec![
            EnsembleMember { probs: vec![0.8, 0.1, 0.1], weight: 0.5 },
            EnsembleMember { probs: vec![0.1, 0.8, 0.1], weight: 0.5 },
        ]),
        ..PredictiveUncertaintyRequest::default()
    };
    let reading = evaluate_decompose(&request).unwrap();
    assert_eq!(reading.status, Status::Ready);
    assert!((reading.value - 0.3098835762452219).abs() < 1e-9);
    let d = reading.decomposition.unwrap();
    assert!((d.epistemic_mi - d.epistemic_kl).abs() < EPS);
    assert_eq!(reading.reference, Reference::ClosedForm(d.total - d.aleatoric));

    // 无 ensemble ⇒ needs_backend（本组件不产后验）。
    match evaluate_decompose(&PredictiveUncertaintyRequest::default()) {
        Err(PredictiveUncertaintyError::NeedsBackend(reason)) => {
            assert!(reason.contains("ensemble_missing"), "{reason}")
        }
        other => panic!("必须产出 NeedsBackend，得到 {other:?}"),
    }

    // 权重和不为 1 ⇒ undetermined（不静默归一化）。
    let bad = PredictiveUncertaintyRequest {
        ensemble: Some(vec![
            EnsembleMember { probs: vec![0.5, 0.5], weight: 0.2 },
            EnsembleMember { probs: vec![0.5, 0.5], weight: 0.2 },
        ]),
        ..PredictiveUncertaintyRequest::default()
    };
    match evaluate_decompose(&bad) {
        Err(PredictiveUncertaintyError::Undetermined(reason)) => {
            assert!(reason.contains("weights_not_normalized"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn calibration_requires_labels_as_reference() {
    let request = PredictiveUncertaintyRequest {
        conf: Some(vec![0.9; 50].into_iter().chain(vec![0.4; 50]).collect()),
        correct: Some(
            vec![1.0; 30]
                .into_iter()
                .chain(vec![0.0; 20])
                .chain(vec![1.0; 20])
                .chain(vec![0.0; 30])
                .collect(),
        ),
        bins: Some(10),
        ..PredictiveUncertaintyRequest::default()
    };
    let reading = evaluate_calibration(&request).unwrap();
    assert_eq!(reading.status, Status::Ready);
    assert!((reading.value - 0.15).abs() < 1e-9);
    assert_eq!(reading.reference, Reference::Missing, "ECE 无闭式参照，如实记 Missing");
    assert_eq!(reading.uncertainty, Uncertainty::Undetermined);
    assert_eq!(reading.reliability.as_ref().unwrap().len(), 2);

    // 无标签 ⇒ missing（不造参照）。
    match evaluate_calibration(&PredictiveUncertaintyRequest {
        conf: Some(vec![0.9]),
        ..PredictiveUncertaintyRequest::default()
    }) {
        Err(PredictiveUncertaintyError::Missing(reason)) => {
            assert!(reason.contains("labels_absent"), "{reason}")
        }
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn conformal_ready_and_prediction_set() {
    let scores: Vec<f64> = (1..=200).map(|i| i as f64 / 201.0).collect();
    let request = PredictiveUncertaintyRequest {
        scores: Some(scores),
        alpha: Some(0.1),
        query_probs: Some(vec![0.55, 0.25, 0.12, 0.05, 0.03]),
        ..PredictiveUncertaintyRequest::default()
    };
    let reading = evaluate_conformal(&request).unwrap();
    assert_eq!(reading.status, Status::Ready);
    assert!((reading.value - 181.0 / 201.0).abs() < EPS);
    assert!((reading.expected_coverage.unwrap() - 181.0 / 201.0).abs() < EPS);
    // q = 181/201 ≈ 0.9005：1-p_y ≤ q ⇒ p_y ≥ 0.0995 ⇒ {0.55, 0.25, 0.12} = [0,1,2]。
    assert_eq!(reading.prediction_set.unwrap(), vec![0, 1, 2]);

    // alpha 越界 ⇒ undetermined。
    match evaluate_conformal(&PredictiveUncertaintyRequest {
        scores: Some(vec![0.5]),
        alpha: Some(1.0),
        ..PredictiveUncertaintyRequest::default()
    }) {
        Err(PredictiveUncertaintyError::Undetermined(reason)) => {
            assert!(reason.contains("alpha_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}
