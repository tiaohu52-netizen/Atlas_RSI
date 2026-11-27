//! X6 接入测试：移植 probe 的 closed-form 测试（闭式参照全部手算），并补充
//! 求值器级的三态语义与诚实边界测试（JL confound / 非等距缝合 / needs_backend）。

use crate::representation_geometry::*;
use crate::{
    NON_AUTHORITIES, OPERATIONS, SCHEMA_REPRESENTATION_GEOMETRY,
    SCHEMA_REPRESENTATION_GEOMETRY_REQUEST,
};

const EPS: f64 = 1e-12;

fn rot(t: f64) -> Vec<Vec<f64>> {
    vec![vec![t.cos(), -t.sin()], vec![t.sin(), t.cos()]]
}

fn matmul(a: &[Vec<f64>], q: &[Vec<f64>]) -> Vec<Vec<f64>> {
    a.iter()
        .map(|row| {
            (0..q[0].len())
                .map(|j| {
                    row.iter()
                        .zip(q.iter().map(|q_row| &q_row[j]))
                        .map(|(u, v)| u * v)
                        .sum()
                })
                .collect()
        })
        .collect()
}

fn request(operation: GeometryOperation) -> RepresentationGeometryRequest {
    RepresentationGeometryRequest {
        schema: SCHEMA_REPRESENTATION_GEOMETRY_REQUEST.into(),
        operation,
        activations: None,
        population: None,
        baseline_population: None,
        null_band: None,
        activations_a: None,
        activations_b: None,
        anchor_idx: None,
        target: None,
        split: None,
        discard: None,
        ridge_lambda: None,
        standard_error: None,
        row_alignment: None,
        provenance: "caller_supplied_fixture".into(),
    }
}

fn sample_ids(n: usize) -> Vec<String> {
    (0..n).map(|index| index.to_string()).collect()
}

// ---------------------------------------------------------------------------
// 契约与 non_authorities（移植 probe 的 integration 测试）
// ---------------------------------------------------------------------------

#[test]
fn contract_extends_representation_and_is_read_only() {
    assert_eq!(SCHEMA_REPRESENTATION_GEOMETRY, "atlas.representation_geometry/1");
    assert_eq!(
        SCHEMA_REPRESENTATION_GEOMETRY_REQUEST,
        "atlas.representation_geometry_request/1"
    );
    assert_eq!(OPERATIONS.len(), 3);
    // operations are added to the EXISTING `representation` component, not a new one.
    assert!(OPERATIONS.iter().all(|(op, _, _)| op.starts_with("representation.")));
    assert!(NON_AUTHORITIES.iter().any(|text| text.contains("real_evidence")));
    assert!(NON_AUTHORITIES.iter().any(|text| text.contains("re-own CKA")));
}

#[test]
fn four_tuple_carries_reference_and_uncertainty() {
    // TwoNN slope closed form: y=3*x => d=3 (mirrors sim E1.a subspace control).
    let x = vec![0.4, 0.8, 1.2, 1.6];
    let y: Vec<f64> = x.iter().map(|value| 3.0 * value).collect();
    let d = twonn_slope(&x, &y).unwrap();
    let reading = Reading {
        schema: SCHEMA_REPRESENTATION_GEOMETRY.into(),
        operation: GeometryOperation::IntrinsicDimension,
        quantity: "intrinsic_dimension".into(),
        value: Some(d),
        reference: GeometryReference::ClosedForm(3.0),
        uncertainty: GeometryUncertainty::Exact,
        provenance: "synthetic-only; TwoNN slope, y=3x".into(),
        status: GeometryStatus::Defined,
        unit: "dimensionless".into(),
        reason: None,
        intrinsic_dimension: None,
        convergence: None,
        stitch: None,
    };
    assert!((reading.value.unwrap() - 3.0).abs() < EPS);
    assert_eq!(reading.unit, "dimensionless");
    assert_eq!(reading.uncertainty, GeometryUncertainty::Exact);
    assert!(matches!(reading.reference, GeometryReference::ClosedForm(_)));
    assert!(reading.provenance.starts_with("synthetic-only"));
}

#[test]
fn cka_reused_edge_matches_j8_closed_form() {
    // Same case as J8/representation.compare: sqrt(5/8)=0.7905694150420949.
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.0, 0.0]];
    let b = vec![vec![1.0, 0.0], vec![0.0, 0.0], vec![0.0, 0.0]];
    let c = linear_cka(&a, &b).unwrap();
    assert!((c - 0.7905694150420949).abs() < EPS);
}

#[test]
fn convergence_and_stitching_closed_form() {
    // Identical population => convergence CKA = 1 (sim E2 s=1 anchor).
    let a = vec![
        vec![1.0, 0.0],
        vec![0.0, 2.0],
        vec![-1.0, 1.0],
        vec![2.0, -1.0],
    ];
    assert!((mean_pairwise_cka(&[a.clone(), a.clone()]).unwrap() - 1.0).abs() < EPS);
    // Isometric relative reps are identical => zero-shot stitching transfers exactly.
    let idx = vec![0usize, 2, 3];
    let ra = relative_rep(&a, &idx).unwrap();
    let q = vec![
        vec![0.6_f64.cos(), -0.6_f64.sin()],
        vec![0.6_f64.sin(), 0.6_f64.cos()],
    ];
    let aq: Vec<Vec<f64>> = a
        .iter()
        .map(|row| {
            vec![
                row[0] * q[0][0] + row[1] * q[1][0],
                row[0] * q[0][1] + row[1] * q[1][1],
            ]
        })
        .collect();
    let rb = relative_rep(&aq, &idx).unwrap();
    for i in 0..ra.len() {
        for j in 0..ra[0].len() {
            assert!((ra[i][j] - rb[i][j]).abs() < EPS);
        }
    }
}

// ---------------------------------------------------------------------------
// 算术原语（移植 probe 的 unit 测试）
// ---------------------------------------------------------------------------

#[test]
fn twonn_slope_recovers_known_d() {
    // y = d*x exactly => least-squares-through-origin slope = d.
    let d = 7.0;
    let x = vec![0.5, 1.0, 1.5, 2.0];
    let y: Vec<f64> = x.iter().map(|value| d * value).collect();
    assert!((twonn_slope(&x, &y).unwrap() - d).abs() < EPS);
}

#[test]
fn twonn_mle_recovers_known_d() {
    // log(mu)=1/d for all => sum=N/d => MLE d=N/(N/d)=d.
    let d = 5.0_f64;
    let mu: Vec<f64> = (0..20).map(|_| (1.0 / d).exp()).collect();
    assert!((twonn_mle(&mu).unwrap() - d).abs() < EPS);
}

#[test]
fn twonn_pipeline_plane_is_near_two() {
    // Uniform planar points avoid the exact distance ties of a regular lattice;
    // fixed LCG keeps the fixture deterministic without external dependencies.
    let mut state = 42_u64;
    let mut draw = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64)
    };
    let mut pts = Vec::new();
    for _ in 0..120 {
        let x = draw();
        let y = draw();
        pts.push(vec![x, y, 0.0]);
    }
    let d = twonn_id(&pts, 0.1).unwrap();
    assert!(d > 1.0 && d < 4.0, "d={d}");
}

#[test]
fn cka_closed_form_matches_j8_case() {
    // J8 closed form: X=[[1,0],[0,1],[0,0]], Y=[[1,0],[0,0],[0,0]] => sqrt(5/8).
    let x = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.0, 0.0]];
    let y = vec![vec![1.0, 0.0], vec![0.0, 0.0], vec![0.0, 0.0]];
    let closed = (5.0_f64 / 8.0).sqrt();
    assert!((linear_cka(&x, &y).unwrap() - closed).abs() < EPS);
}

#[test]
fn cka_orthogonal_invariance_and_identity() {
    let x = vec![
        vec![1.0, 2.0],
        vec![3.0, -1.0],
        vec![0.5, 4.0],
        vec![-2.0, 1.0],
    ];
    let q = rot(0.9);
    let xq = matmul(&x, &q);
    assert!((linear_cka(&x, &x).unwrap() - 1.0).abs() < EPS);
    assert!((linear_cka(&x, &xq).unwrap() - 1.0).abs() < EPS);
}

#[test]
fn population_convergence_identical_is_one() {
    let a = vec![
        vec![1.0, 0.0],
        vec![0.0, 2.0],
        vec![-1.0, 1.0],
        vec![2.0, -1.0],
    ];
    let mats = vec![a.clone(), a.clone(), a.clone()];
    assert!((mean_pairwise_cka(&mats).unwrap() - 1.0).abs() < EPS);
}

#[test]
fn relative_rep_isometry_invariance() {
    let a = vec![
        vec![1.0, 2.0],
        vec![3.0, 0.5],
        vec![-1.0, 4.0],
        vec![2.0, -2.0],
        vec![0.0, 1.0],
    ];
    let idx = vec![0usize, 2, 4];
    let ra = relative_rep(&a, &idx).unwrap();
    let q = rot(1.3);
    let aq = matmul(&a, &q);
    let rb = relative_rep(&aq, &idx).unwrap(); // anchors rotate with the space
    for i in 0..ra.len() {
        for j in 0..ra[0].len() {
            assert!((ra[i][j] - rb[i][j]).abs() < EPS, "iso gap at {i},{j}");
        }
    }
}

#[test]
fn relative_rep_non_isometric_changes() {
    let a = vec![
        vec![1.0, 2.0],
        vec![3.0, 0.5],
        vec![-1.0, 4.0],
        vec![2.0, -2.0],
    ];
    let idx = vec![0usize, 2, 3];
    let ra = relative_rep(&a, &idx).unwrap();
    let m = vec![vec![3.0, 0.0], vec![0.0, 0.3]]; // anisotropic scaling
    let am = matmul(&a, &m);
    let rb = relative_rep(&am, &idx).unwrap();
    let gap: f64 = (0..ra.len())
        .map(|i| {
            (0..ra[0].len())
                .map(|j| (ra[i][j] - rb[i][j]).abs())
                .sum::<f64>()
        })
        .sum();
    assert!(gap > 0.05, "non-iso gap={gap}");
}

#[test]
fn ridge_readout_closed_form() {
    // R=[[1,0],[0,1],[1,1]], t=R@[2,3]=[2,3,5] => ridge(lam~0) recovers w=[2,3].
    let r = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let t = vec![2.0, 3.0, 5.0];
    let pred = ridge_fit_predict(&r, &t, &r, 1e-10).unwrap();
    for i in 0..3 {
        assert!((pred[i] - t[i]).abs() < 1e-6, "pred={pred:?}");
    }
    assert!((r2_score(&t, &pred).unwrap() - 1.0).abs() < 1e-9);
}

#[test]
fn stitch_isometric_perfect_transfer() {
    // r_B == r_A under isometry => applying A's readout to B gives identical preds.
    let a = vec![
        vec![1.0, 2.0],
        vec![3.0, 0.5],
        vec![-1.0, 4.0],
        vec![2.0, -2.0],
        vec![0.0, 1.0],
        vec![1.0, -1.0],
    ];
    let idx = vec![0usize, 2, 4];
    let ra = relative_rep(&a, &idx).unwrap();
    let rb = relative_rep(&matmul(&a, &rot(0.7)), &idx).unwrap();
    let t: Vec<f64> = ra.iter().map(|r| r[0] * 2.0 + r[1] - 0.5 * r[2]).collect();
    let pa = ridge_fit_predict(&ra[..4], &t[..4], &ra[4..], 1e-9).unwrap();
    let pb = ridge_fit_predict(&ra[..4], &t[..4], &rb[4..], 1e-9).unwrap();
    for i in 0..pa.len() {
        assert!((pa[i] - pb[i]).abs() < 1e-7);
    }
}

#[test]
fn status_needs_backend_is_honest() {
    assert!(matches!(
        activation_status(false, false),
        GeometryStatus::NeedsBackend { .. }
    ));
    assert_eq!(activation_status(true, false), GeometryStatus::Ready);
    assert_eq!(activation_status(false, true), GeometryStatus::Ready);
}

// ---------------------------------------------------------------------------
// 求值器级三态语义与诚实边界
// ---------------------------------------------------------------------------

fn planar_points() -> Vec<Vec<f64>> {
    let mut state = 42_u64;
    let mut draw = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64)
    };
    (0..120)
        .map(|_| {
            let x = draw();
            let y = draw();
            vec![x, y, 0.0]
        })
        .collect()
}

#[test]
fn intrinsic_dimension_evaluator_recovers_planted_dimension() {
    let mut req = request(GeometryOperation::IntrinsicDimension);
    req.activations = Some(planar_points());
    req.discard = Some(0.1);
    let reading = evaluate_intrinsic_dimension(&req);
    assert_eq!(reading.status, GeometryStatus::Ready, "{reading:#?}");
    let value = reading.value.expect("ID estimate");
    assert!(value > 1.0 && value < 4.0, "id={value}");
    // 无理论参照 => Missing；单 trial 无方差界 => Undetermined（不补 0）。
    assert!(matches!(reading.reference, GeometryReference::Missing));
    assert_eq!(reading.uncertainty, GeometryUncertainty::Undetermined);
    let detail = reading.intrinsic_dimension.expect("ID detail");
    assert!(detail.estimate.is_some());
    assert!(detail.mle.is_some());
    assert!(detail.n_points >= 3);
    assert_eq!(detail.discard, 0.1);
}

#[test]
fn intrinsic_dimension_without_discard_is_undetermined() {
    let mut req = request(GeometryOperation::IntrinsicDimension);
    req.activations = Some(planar_points());
    let reading = evaluate_intrinsic_dimension(&req);
    assert_eq!(reading.status, GeometryStatus::Undetermined, "{reading:#?}");
    assert!(reading.value.is_none());
    assert!(reading.reason.is_some());
}

#[test]
fn convergence_gain_is_relative_to_baseline_not_null_band() {
    let a = vec![
        vec![1.0, 0.0],
        vec![0.0, 2.0],
        vec![-1.0, 1.0],
        vec![2.0, -1.0],
    ];
    let c = vec![
        vec![0.0, 1.0],
        vec![1.0, 0.0],
        vec![-1.0, -1.0],
        vec![2.0, 2.0],
    ];
    // 有零带、无基线：mean=1，但不得相对零带计算增益。
    let mut req = request(GeometryOperation::Convergence);
    req.population = Some(vec![a.clone(), a.clone()]);
    req.null_band = Some(0.0);
    let reading = evaluate_convergence(&req);
    assert_eq!(reading.status, GeometryStatus::Ready, "{reading:#?}");
    assert!((reading.value.unwrap() - 1.0).abs() < EPS);
    assert!(matches!(reading.reference, GeometryReference::NullBand(_)));
    let detail = reading.convergence.expect("convergence detail");
    assert!(detail.convergence_gain.is_none(), "缺基线时不得相对零带计算增益");
    assert!(detail.note.is_some());

    // 有基线：增益 = mean - baseline_mean，参照为 Baseline。
    let mut req = request(GeometryOperation::Convergence);
    req.population = Some(vec![a.clone(), a.clone()]);
    req.baseline_population = Some(vec![a.clone(), c.clone()]);
    let reading = evaluate_convergence(&req);
    assert_eq!(reading.status, GeometryStatus::Ready, "{reading:#?}");
    assert!(matches!(reading.reference, GeometryReference::Baseline(_)));
    let detail = reading.convergence.expect("convergence detail");
    let baseline = detail.baseline_mean_pairwise_cka.expect("baseline mean");
    let gain = detail.convergence_gain.expect("convergence gain");
    assert!((gain - (1.0 - baseline)).abs() < EPS);
    assert_eq!(detail.n_models, 2);
    assert_eq!(detail.expected_pairs, 1);
}

#[test]
fn stitch_isometric_transfers_exactly() {
    let a = vec![
        vec![1.0, 2.0],
        vec![3.0, 0.5],
        vec![-1.0, 4.0],
        vec![2.0, -2.0],
        vec![0.0, 1.0],
        vec![1.0, -1.0],
    ];
    let idx = vec![0usize, 2, 4];
    let ra = relative_rep(&a, &idx).unwrap();
    let aq = matmul(&a, &rot(0.7));
    let target: Vec<f64> = ra.iter().map(|r| r[0] * 2.0 + r[1] - 0.5 * r[2]).collect();
    let mut req = request(GeometryOperation::Stitch);
    req.activations_a = Some(a);
    req.activations_b = Some(aq);
    req.anchor_idx = Some(idx);
    req.target = Some(target);
    req.split = Some(Split {
        train: vec![0, 1, 2, 3],
        test: vec![4, 5],
    });
    req.ridge_lambda = Some(1e-9);
    req.row_alignment = Some(RowAlignment {
        declaration: "same_sample_ids_same_order".into(),
        left_sample_ids: sample_ids(6),
        right_sample_ids: sample_ids(6),
    });
    let reading = evaluate_stitch(&req);
    assert_eq!(reading.status, GeometryStatus::Ready, "{reading:#?}");
    let detail = reading.stitch.expect("stitch detail");
    assert!(detail.relative_distortion.unwrap() < 1e-9);
    assert!((detail.r2_stitch.unwrap() - 1.0).abs() < 1e-9);
    assert!(detail.prediction_gap.unwrap() < 1e-9);
    assert!(detail.isometry_required);
}

#[test]
fn stitch_non_isometric_reports_degradation_honestly() {
    let a = vec![
        vec![1.0, 2.0],
        vec![3.0, 0.5],
        vec![-1.0, 4.0],
        vec![2.0, -2.0],
        vec![0.0, 1.0],
        vec![1.0, -1.0],
    ];
    let idx = vec![0usize, 2, 4];
    let ra = relative_rep(&a, &idx).unwrap();
    let m = vec![vec![3.0, 0.0], vec![0.0, 0.3]]; // anisotropic scaling
    let am = matmul(&a, &m);
    let target: Vec<f64> = ra.iter().map(|r| r[0] * 2.0 + r[1] - 0.5 * r[2]).collect();
    let mut req = request(GeometryOperation::Stitch);
    req.activations_a = Some(a);
    req.activations_b = Some(am);
    req.anchor_idx = Some(idx);
    req.target = Some(target);
    req.split = Some(Split {
        train: vec![0, 1, 2, 3],
        test: vec![4, 5],
    });
    req.ridge_lambda = Some(1e-9);
    req.row_alignment = Some(RowAlignment {
        declaration: "same_sample_ids_same_order".into(),
        left_sample_ids: sample_ids(6),
        right_sample_ids: sample_ids(6),
    });
    let reading = evaluate_stitch(&req);
    assert_eq!(reading.status, GeometryStatus::Ready, "{reading:#?}");
    let detail = reading.stitch.expect("stitch detail");
    assert!(detail.relative_distortion.unwrap() > 0.0, "非等距应有失真");
    assert!(detail.r2_stitch.is_some(), "负 R² 也要如实报，不折叠成 0");
    assert!(detail.r2_stitch.unwrap() < detail.r2_within.unwrap());
    assert!(reading.reason.is_some(), "应说明非等距前提");
}

#[test]
fn needs_backend_when_activations_absent() {
    let req = request(GeometryOperation::IntrinsicDimension);
    let reading = evaluate_intrinsic_dimension(&req);
    assert!(
        matches!(reading.status, GeometryStatus::NeedsBackend { .. }),
        "{reading:#?}"
    );
    assert!(reading.value.is_none());
}

#[test]
fn stitch_requires_row_alignment_declaration() {
    let a = vec![
        vec![1.0, 2.0],
        vec![3.0, 0.5],
        vec![-1.0, 4.0],
        vec![2.0, -2.0],
        vec![0.0, 1.0],
        vec![1.0, -1.0],
    ];
    let idx = vec![0usize, 2, 4];
    let ra = relative_rep(&a, &idx).unwrap();
    let target: Vec<f64> = ra.iter().map(|r| r[0] * 2.0 + r[1] - 0.5 * r[2]).collect();
    let mut req = request(GeometryOperation::Stitch);
    req.activations_a = Some(a.clone());
    req.activations_b = Some(a);
    req.anchor_idx = Some(idx);
    req.target = Some(target);
    req.split = Some(Split {
        train: vec![0, 1, 2, 3],
        test: vec![4, 5],
    });
    req.ridge_lambda = Some(1e-9);
    let reading = evaluate_stitch(&req);
    assert_eq!(reading.status, GeometryStatus::Missing, "{reading:#?}");
    assert!(reading.value.is_none());
}
