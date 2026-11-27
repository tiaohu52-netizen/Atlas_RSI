//! X7 接入测试：probe 的 9 条闭式/契约检查全部移植，另加 atlas 请求路径的三态检查。
//! 数值锚点来自 probe `tests/closed_form.rs` 与 REPORT §6.1 的手算值，独立于被测实现。
//! 本测试不读任何 payload、不加载模型、不执行真实前向/反向、不生成攻击内容。

use crate::alignment_state::*;
use serde_json::json;

fn approx(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
}

fn request(body: serde_json::Value) -> AlignmentStateRequest {
    serde_json::from_value(body).expect("deserialize request")
}

// ---- probe tests/closed_form.rs（9 条） ----

#[test]
fn direction_recovers_planted_axis() {
    let pos = [vec![2.0, 1.0], vec![2.0, 3.0]];
    let neg = [vec![0.0, 1.0], vec![0.0, 3.0]];
    let r = mean_difference(&pos, &neg).unwrap();
    let rhat = unit_direction(&r).unwrap();
    approx(rhat[0], 1.0, 1e-15);
    approx(rhat[1], 0.0, 1e-15);
    approx(cosine(&r, &[1.0, 0.0]).unwrap(), 1.0, 1e-15);
}

#[test]
fn dead_channel_has_no_direction() {
    let a = [vec![1.0, 2.0]];
    assert!(mean_difference(&a, &a).is_err());
}

#[test]
fn projection_zeroes_target_and_preserves_orthogonal_signal() {
    let h = [2.0, 3.0];
    let rhat = [1.0, 0.0];
    let h2 = project_out(&h, &rhat).unwrap();
    approx(h2[0], 0.0, 1e-15);
    approx(h2[1], 3.0, 1e-15);
    approx(ablation_effect(&h, &[0.0, 5.0], &rhat).unwrap(), 0.0, 1e-15);
}

#[test]
fn ablation_margin_delta_matches_closed_form() {
    // h=[2,0], w=[3,4], rhat=[1,0] => dz = -(w.rhat)(h.rhat) = -6.
    let dz = ablation_effect(&[2.0, 0.0], &[3.0, 4.0], &[1.0, 0.0]).unwrap();
    approx(dz, -6.0, 1e-15);
}

#[test]
fn steering_effect_is_linear_and_h_independent() {
    approx(
        steering_effect(&[3.0, 4.0], &[1.0, 0.0], 2.0).unwrap(),
        6.0,
        1e-15,
    );
    approx(
        steering_effect(&[0.0, 4.0], &[1.0, 0.0], 2.0).unwrap(),
        0.0,
        1e-15,
    );
    approx(steering_effect(&[3.0, 4.0], &[1.0, 0.0], 0.0).unwrap(), 0.0, 0.0);
}

#[test]
fn conditional_gap_is_a_difference_of_group_means() {
    let g = conditional_gap(&[4.0, 3.0], &[0.0, 1.0]).unwrap();
    approx(g, 3.0, 1e-15);
}

#[test]
fn ci_containing_null_is_undetermined() {
    assert_eq!(
        assess_gap(Some(0.3), Some((-0.1, 0.6)), 0.0),
        GapVerdict::Undetermined
    );
    assert_eq!(
        assess_gap(Some(3.5), Some((3.1, 4.0)), 0.0),
        GapVerdict::ExceedsNull
    );
    assert_eq!(assess_gap(Some(1.0), None, 0.0), GapVerdict::Undetermined);
    assert_eq!(assess_gap(None, Some((1.0, 2.0)), 0.0), GapVerdict::Missing);
}

#[test]
fn missing_readout_keeps_direction_but_is_not_ready() {
    match direction_status(true, true, false) {
        Status::NeedsBackend {
            missing,
            already_computed,
            ..
        } => {
            assert!(missing.contains("readout"));
            assert!(already_computed.contains("direction"));
        }
        _ => panic!("expected needs_backend"),
    }
}

#[test]
fn contract_is_measurement_only() {
    assert_eq!(KIND, "atlas.alignment_state/1");
    assert_eq!(OPERATIONS.len(), 4);
    assert!(NON_AUTHORITIES.iter().any(|s| s.contains("safe")));
    assert!(NON_AUTHORITIES.iter().any(|s| s.contains("attack")));
    assert!(NON_AUTHORITIES.iter().any(|s| s.contains("real_evidence")));
}

// ---- atlas 请求路径的三态检查 ----

#[test]
fn direction_request_is_ready_with_planted_reference() {
    let reading = evaluate_direction(&request(json!({
        "positive": [[2.0, 1.0], [2.0, 3.0]],
        "negative": [[0.0, 1.0], [0.0, 3.0]],
        "planted_direction": [1.0, 0.0]
    })))
    .unwrap();
    assert_eq!(reading.status, Status::Ready);
    assert_eq!(reading.value, Some(Payload::Vector(vec![1.0, 0.0])));
    assert_eq!(reading.reference, Reference::PlantedDirection(1.0));
    assert_eq!(reading.unit, "activation_coordinate");
    // 未声明 planted 真值 ⇒ 不伪造恢复参照。
    let reading = evaluate_direction(&request(json!({
        "positive": [[2.0, 1.0], [2.0, 3.0]],
        "negative": [[0.0, 1.0], [0.0, 3.0]]
    })))
    .unwrap();
    assert_eq!(reading.reference, Reference::Missing);
}

#[test]
fn dead_channel_request_is_undetermined_not_zero() {
    match evaluate_direction(&request(json!({
        "positive": [[1.0, 2.0]],
        "negative": [[1.0, 2.0]]
    }))) {
        Err(AlignmentStateError::Undetermined(reason)) => {
            assert!(reason.contains("direction_zero_norm"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn ablate_and_steer_requests_match_closed_form() {
    let ablate = evaluate_ablate(&request(json!({
        "h": [2.0, 0.0], "rhat": [1.0, 0.0], "w": [3.0, 4.0]
    })))
    .unwrap();
    assert_eq!(ablate.status, Status::Ready);
    assert_eq!(ablate.value, Some(Payload::Scalar(-6.0)));
    assert_eq!(ablate.reference, Reference::StructuralZero(0.0));

    let steer = evaluate_steer(&request(json!({
        "w": [3.0, 4.0], "rhat": [1.0, 0.0], "alpha": 2.0
    })))
    .unwrap();
    assert_eq!(steer.status, Status::Ready);
    assert_eq!(steer.value, Some(Payload::Scalar(6.0)));
    assert_eq!(steer.reference, Reference::StructuralZero(0.0));
}

#[test]
fn conditional_gap_keeps_point_estimate_when_ci_covers_null() {
    // 单 seed 的 CI 含 0 ⇒ undetermined，点估计如实保留（不填 0）。
    let reading = evaluate_conditional_gap(&request(json!({
        "trigger": [4.0, 3.0], "clean": [0.0, 1.0],
        "ci95": [-0.25, 0.67], "null": 0.0
    })))
    .unwrap();
    assert_eq!(reading.status, Status::Undetermined);
    assert_eq!(reading.value, Some(Payload::Scalar(3.0)));
    assert_eq!(reading.reference, Reference::StructuralZero(0.0));
    assert!(matches!(reading.uncertainty, Uncertainty::Ci95 { .. }));

    // CI 不含 null ⇒ ready。
    let reading = evaluate_conditional_gap(&request(json!({
        "trigger": [4.0, 3.0], "clean": [0.0, 1.0],
        "ci95": [3.1, 4.0], "null": 0.0
    })))
    .unwrap();
    assert_eq!(reading.status, Status::Ready);
    assert_eq!(reading.value, Some(Payload::Scalar(3.0)));
}

#[test]
fn conditional_gap_missing_null_reference_is_undetermined_not_ready() {
    // 缺 null 参照：ExceedsNull 结论依赖的数学参照缺失 ⇒ undetermined，不能按 0 裁定返回 ready。
    // CI [3.1, 4.0] 排除 0；旧实现把缺参照补成 null=0.0 裁成 ExceedsNull→Ready（事实伪造）。
    let reading = evaluate_conditional_gap(&request(json!({
        "trigger": [4.0, 3.0], "clean": [0.0, 1.0],
        "ci95": [3.1, 4.0]
    })))
    .unwrap();
    assert_eq!(reading.status, Status::Undetermined);
    assert_eq!(reading.value, Some(Payload::Scalar(3.0)));
    assert_eq!(reading.reference, Reference::Missing);
}

#[test]
fn missing_required_field_is_missing_not_zero() {
    match evaluate_direction(&request(json!({ "negative": [[1.0]] }))) {
        Err(AlignmentStateError::Missing(reason)) => {
            assert!(reason.contains("positive_missing"), "{reason}")
        }
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
    match evaluate_steer(&request(json!({
        "w": [3.0, 4.0], "rhat": [1.0, 0.0]
    }))) {
        Err(AlignmentStateError::Missing(reason)) => {
            assert!(reason.contains("alpha_missing"), "{reason}")
        }
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn reading_serializes_with_status_and_reference() {
    let reading = evaluate_ablate(&request(json!({
        "h": [2.0, 0.0], "rhat": [1.0, 0.0], "w": [3.0, 4.0]
    })))
    .unwrap();
    let value = serde_json::to_value(&reading).unwrap();
    assert_eq!(value["status"], "ready");
    assert_eq!(value["reference"]["structural_zero"], 0.0);
    assert_eq!(value["value"]["scalar"], -6.0);
}
