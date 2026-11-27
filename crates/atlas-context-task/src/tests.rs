//! X2 接入测试：probe 的 19 条闭式/契约检查全部移植，另加 atlas 请求路径的三态检查。
//! 数值锚点来自 probe `sim/results.json`（synthetic-only，seed 20261108），独立于被测实现。

use crate::context_task::*;
use serde_json::json;

fn request(body: serde_json::Value) -> ContextTaskRequest {
    serde_json::from_value(body).expect("deserialize request")
}

// ---- probe lib.rs 单元测试（14 条） ----

#[test]
fn mean_difference_closed_form() {
    let v = mean_activation_difference(
        &[vec![3.0, 1.0], vec![5.0, 2.0]],
        &[vec![1.0, 1.0], vec![3.0, 2.0]],
    )
    .unwrap();
    assert_eq!(v, vec![2.0, 0.0]);
}

#[test]
fn linear_injection_effect_is_wv() {
    let h = vec![1.0, 2.0];
    let v = vec![2.0, 0.0];
    let w = vec![vec![1.0, 3.0], vec![0.0, 1.0]];
    let b = vec![5.0, 7.0];
    let base = linear_readout(&h, &w, &b).unwrap();
    let patched = linear_readout(&additive_injection(&h, &v, 1.0).unwrap(), &w, &b).unwrap();
    let effect: Vec<f64> = patched.iter().zip(&base).map(|(p, b)| p - b).collect();
    assert_eq!(effect, vec![2.0, 0.0]);
    assert_eq!(effect, linear_injection_effect(&v, &w).unwrap());
}

#[test]
fn target_margin_hand_check() {
    assert!((logit_margin(&[3.0, 1.0, 0.0], 0).unwrap() - 2.5).abs() < 1e-12);
}

#[test]
fn induction_closed_form_beta4_three_others() {
    let m = induction_closed_form(4.0, 3).unwrap();
    let closed = 4.0_f64.exp() / (4.0_f64.exp() + 3.0);
    assert!((m - closed).abs() < 1e-12);
    assert!((m - 0.9479149938275157).abs() < 1e-12);
}

#[test]
fn attention_mass_selects_successor() {
    assert!((attention_mass(&[0.1, 0.7, 0.2], &[1]).unwrap() - 0.7).abs() < 1e-12);
}

#[test]
fn no_shift_control_has_no_target_advantage() {
    let advantage = logit_advantage(&[3.0, 1.0, 1.0, 1.0], 1, &[2, 3]).unwrap();
    assert!(advantage.abs() < 1e-12);
}

#[test]
fn softmax_uniform_when_value_path_dead() {
    let p = softmax(&[0.0; 8]).unwrap();
    assert!((p[2] - 0.125).abs() < 1e-12);
}

#[test]
fn icl_shift_references_zero_shot() {
    assert_eq!(icl_shift(&[3.0, 5.0], &[1.0, 2.0]).unwrap(), vec![2.0, 3.0]);
}

#[test]
fn ci_containing_zero_is_undetermined() {
    assert_eq!(effect_status(Some((-0.19, 0.38))), Status::Undetermined);
    assert_eq!(effect_status(Some((2.0, 3.0))), Status::Ready);
    assert_eq!(effect_status(None), Status::Undetermined);
}

#[test]
fn percentile_interval_linear_convention() {
    let (lo, hi) = percentile_interval(&[0.0, 1.0, 2.0, 3.0], 0.5).unwrap();
    assert!((lo - 0.75).abs() < 1e-12);
    assert!((hi - 2.25).abs() < 1e-12);
}

#[test]
fn missing_value_is_not_zero() {
    let r = ContextTaskReading {
        quantity: "effect".into(),
        value: None,
        reference: Reference::Missing,
        uncertainty: Uncertainty::Undetermined,
        provenance: "no witness".into(),
        status: Status::Missing,
        unit: "logit".into(),
    };
    assert!(r.value.is_none());
}

#[test]
fn needs_backend_keeps_partial_result() {
    assert!(matches!(
        function_vector_status(true, false, true),
        Status::NeedsBackend { already_computed, .. }
            if already_computed == "mean-difference vector from paired activations"
    ));
}

#[test]
fn shape_mismatch_is_error() {
    assert!(mean_activation_difference(&[vec![1.0]], &[vec![1.0, 2.0]]).is_err());
}

#[test]
fn empty_sets_are_error() {
    assert!(icl_shift(&[], &[]).is_err());
}

// ---- probe tests/closed_form.rs（5 条） ----

#[test]
fn contract_is_read_only_and_self_contained() {
    assert_eq!(KIND, "atlas.context_task/1");
    assert_eq!(OPERATIONS.len(), 4);
    assert!(NON_AUTHORITIES.iter().any(|s| s.contains("real_evidence")));
    assert!(NON_AUTHORITIES
        .iter()
        .any(|s| s.contains("parameter task vectors")));
}

#[test]
fn induction_mass_and_antipodal_softmax_match_numpy() {
    let beta = 4.0;
    let gain = 4.0;
    let n = 3.0;
    let mass = induction_closed_form(beta, 3).unwrap();
    assert!((mass - 0.9479149938275157).abs() < 1e-12);
    let rho = (1.0 - mass) / n;
    let gp = gain * mass;
    let gr = gain * rho;
    // 序列值 [0,2,3,5]；词表还含反足 [4,6,7,1]。
    let logits = vec![gr, -gr, gp, gr, -gr, gr, -gp, -gr];
    let p = softmax(&logits).unwrap();
    assert!((p[2] - 0.8801390302497799).abs() < 1e-12);
    let margin = logit_advantage(&logits, 2, &[0]).unwrap();
    assert!((margin - 3.7222133004134164).abs() < 1e-12);
}

#[test]
fn full_pool_icl_shift_closed_form() {
    // 平衡反足池：表示位移 1，margin 位移 gain*V/(V-1)。
    let mut effect = vec![0.0; 8];
    effect[2] = 2.0 * 8.0 / 7.0;
    let shift = logit_margin(&effect, 2).unwrap();
    assert!((shift - 2.2857142857142856).abs() < 1e-12);
}

#[test]
fn ambiguous_effect_keeps_nonzero_point_and_undetermined() {
    let samples = [-1.0, -0.5, 0.0, 0.5, 1.0];
    let (lo, hi) = percentile_interval(&samples, 0.05).unwrap();
    let r = ContextTaskReading {
        quantity: "ambiguous_function_vector_effect".into(),
        value: Some(Payload::Scalar(0.0952380952380949)),
        reference: Reference::ZeroShot(-0.016180702132093605),
        uncertainty: Uncertainty::BootstrapCi {
            low: lo,
            high: hi,
            draws: 2000,
        },
        provenance: "synthetic-only; conflicting same-input examples".into(),
        status: effect_status(Some((lo, hi))),
        unit: "logit".into(),
    };
    assert_eq!(r.status, Status::Undetermined);
    assert!(matches!(r.value, Some(Payload::Scalar(v)) if v != 0.0));
}

#[test]
fn ready_requires_witness_backend_and_control() {
    assert_eq!(function_vector_status(true, true, true), Status::Ready);
    assert_eq!(function_vector_status(true, true, false), Status::Undetermined);
    assert!(matches!(
        function_vector_status(false, true, true),
        Status::NeedsBackend { .. }
    ));
}

// ---- atlas 请求路径的三态检查 ----

#[test]
fn function_vector_request_is_ready() {
    let reading = evaluate_function_vector(&request(json!({
        "present": [[3.0, 1.0], [5.0, 2.0]],
        "absent": [[1.0, 1.0], [3.0, 2.0]],
        "site": "layer_0.pos_3"
    })))
    .unwrap();
    assert_eq!(reading.status, Status::Ready);
    assert_eq!(
        reading.value,
        Some(Payload::Vector(vec![2.0, 0.0]))
    );
    assert_eq!(reading.unit, "activation_coordinate");
}

#[test]
fn function_vector_effect_requires_injection_witness() {
    // 有闭式算术但无 do 注入见证 ⇒ NeedsBackend（不把激活差叫因果效应）。
    match evaluate_function_vector_effect(&request(json!({
        "h": [1.0, 2.0], "v": [2.0, 0.0], "alpha": 1.0,
        "w": [[1.0, 3.0], [0.0, 1.0]], "b": [5.0, 7.0],
        "target": 0, "control": true
    }))) {
        Err(ContextTaskError::NeedsBackend(reason)) => {
            assert!(reason.contains("additive activation injection executor"), "{reason}")
        }
        other => panic!("必须产出 NeedsBackend，得到 {other:?}"),
    }
    // 声明注入见证 + 对照 ⇒ ready，且效应 = α W v。
    let reading = evaluate_function_vector_effect(&request(json!({
        "h": [1.0, 2.0], "v": [2.0, 0.0], "alpha": 1.0,
        "w": [[1.0, 3.0], [0.0, 1.0]], "b": [5.0, 7.0],
        "target": 0, "injection_witness": true, "control": true
    })))
    .unwrap();
    assert_eq!(reading.status, Status::Ready);
    assert_eq!(reading.value, Some(Payload::Scalar(2.0)));
    assert_eq!(reading.reference, Reference::ClosedForm(2.0));
}

#[test]
fn icl_shift_keeps_point_estimate_when_ci_covers_zero() {
    let reading = evaluate_icl_shift(&request(json!({
        "k_shot": [3.0, 5.0], "zero_shot": [1.0, 2.0],
        "samples": [-1.0, -0.5, 0.0, 0.5, 1.0], "ci_alpha": 0.05
    })))
    .unwrap();
    assert_eq!(reading.status, Status::Undetermined);
    assert_eq!(reading.value, Some(Payload::Vector(vec![2.0, 3.0])));
    assert!(matches!(reading.uncertainty, Uncertainty::BootstrapCi { .. }));
}

#[test]
fn missing_required_field_is_missing_not_zero() {
    match evaluate_function_vector(&request(json!({ "absent": [[1.0]] }))) {
        Err(ContextTaskError::Missing(reason)) => assert!(reason.contains("present_missing"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}
