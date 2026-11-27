//! 权重编辑 IR 的定向验证：已知真值小矩阵，不依赖模型或后端。

use super::*;
use crate::schema::{SCHEMA_WEIGHT_EDIT_REQUEST, SCHEMA_WEIGHT_EDIT_RESULT};

fn parent() -> Vec<f64> {
    // 3×3，行主序。
    vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
}

fn request(edits: Vec<WeightEdit>, preservation: Vec<PreservationConstraint>) -> WeightEditRequest {
    let matrix = parent();
    WeightEditRequest {
        schema: SCHEMA_WEIGHT_EDIT_REQUEST.into(),
        id: "test-program".into(),
        target: "model.layers.0.mlp.down_proj.weight".into(),
        parent_digest: matrix_digest(&matrix),
        parent_matrix: matrix,
        rows: 3,
        cols: 3,
        edits,
        preservation,
        drift_tolerance: 1e-9,
        numeric_tolerance: 1e-12,
    }
}

fn edit(id: &str, alpha: f64, u: Vec<f64>, v: Vec<f64>) -> WeightEdit {
    WeightEdit {
        id: id.into(),
        target: "model.layers.0.mlp.down_proj.weight".into(),
        alpha,
        terms: vec![RankOneTerm { coefficient: 1.0, u, v }],
        actor: None,
        reason: None,
    }
}

#[test]
fn rank_one_edit_matches_hand_computed_delta() {
    // ΔW = 2·e0·e1ᵀ：只在 (0,1) 加 2。
    let req = request(vec![edit("e1", 2.0, vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0])], vec![]);
    let result = evaluate_edit_program(&req).expect("求值应成功");
    assert_eq!(result.authority, "proposal");
    assert_eq!(result.result_matrix[1], 4.0); // 2 + 2
    assert_eq!(result.result_matrix[0], 1.0);
    assert!((result.certificates[0].delta_frobenius - 2.0).abs() < 1e-12);
    assert!(result.all_within_tolerance); // 无受保护行 ⇒ 只看有限性
    assert_eq!(result.applied_edits, 1);
}

#[test]
fn preservation_projects_direction_into_null_space() {
    // 受保护行 x = (1,1,0)。方向 v = e0 投影后 v' = (0.5,-0.5,0)，
    // ΔW·x = 0（闭式），漂移证书必须 ≤ 容差。
    let constraint = PreservationConstraint {
        id: "old-task-1".into(),
        target: "model.layers.0.mlp.down_proj.weight".into(),
        rows: vec![1.0, 1.0, 0.0],
        row_count: 1,
        row_width: 3,
        provenance: Some("fixture".into()),
    };
    let req = request(
        vec![edit("e1", 3.0, vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0])],
        vec![constraint],
    );
    let result = evaluate_edit_program(&req).expect("求值应成功");
    let cert = &result.certificates[0];
    assert_eq!(cert.protected_row_drifts.len(), 1);
    assert!(cert.protected_row_drifts[0] <= 1e-9, "漂移 {}", cert.protected_row_drifts[0]);
    assert!(cert.protected_drift_bound <= 1e-9);
    assert!(cert.within_tolerance);
    assert_eq!(result.preserved_rows_used, 1);
    // 手算：v' = (0.5,-0.5,0)，ΔW = 3·e0·v'ᵀ ⇒ 行0 = (1.5,-1.5,0)。
    assert!((result.result_matrix[0] - 2.5).abs() < 1e-12);
    assert!((result.result_matrix[1] - 0.5).abs() < 1e-12);
}

#[test]
fn unprojected_direction_would_drift_and_projection_prevents_it() {
    // 同一方向不做保留时漂移非零：用无约束程序对照。
    let free = request(vec![edit("e1", 3.0, vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0])], vec![]);
    let result = evaluate_edit_program(&free).unwrap();
    // ΔW·x = 3·e0·(e0·(1,1,0)) = 3 ⇒ ‖·‖ = 3。
    let x = [1.0, 1.0, 0.0];
    let drift: f64 = (0..3)
        .map(|i| {
            let s: f64 = (0..3).map(|j| (result.result_matrix[i * 3 + j] - parent()[i * 3 + j]) * x[j]).sum();
            s * s
        })
        .sum::<f64>()
        .sqrt();
    assert!((drift - 3.0).abs() < 1e-12);
}

#[test]
fn inverse_program_restores_parent() {
    let constraint = PreservationConstraint {
        id: "p".into(),
        target: "model.layers.0.mlp.down_proj.weight".into(),
        rows: vec![1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
        row_count: 2,
        row_width: 3,
        provenance: None,
    };
    let req = request(
        vec![
            edit("a", 1.5, vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0]),
            edit("b", -0.7, vec![0.0, 1.0, 0.0], vec![0.0, 0.0, 1.0]),
        ],
        vec![constraint],
    );
    let forward = evaluate_edit_program(&req).unwrap();
    assert!(forward.all_within_tolerance);
    // 逆程序：α 取负、顺序颠倒、锚点 = 结果摘要。
    assert_eq!(forward.inverse.parent_digest, forward.result_digest);
    assert_eq!(forward.inverse.edits[0].id, "b");
    assert_eq!(forward.inverse.edits[0].alpha, 0.7);
    assert_eq!(forward.inverse.edits[1].alpha, -1.5);
    // 用逆程序对结果矩阵再求值，应回到父矩阵（容差内）。
    // to_request 是原生回滚路径：口径随程序走，调用方只补矩阵数值。
    let inverse_req = forward.inverse.to_request(forward.result_matrix.clone(), 3, 3);
    let restored = evaluate_edit_program(&inverse_req).unwrap();
    let max_diff = restored.result_matrix.iter().zip(parent())
        .map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    assert!(max_diff < 1e-9, "回滚最大差 {max_diff}");
}

#[test]
fn composition_is_sequential_and_task_vector_subtraction_works() {
    // 两条同方向编辑 α=2 与 α=-2 ⇒ 净效应为零（任务向量加减）。
    let req = request(
        vec![
            edit("add", 2.0, vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]),
            edit("sub", -2.0, vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]),
        ],
        vec![],
    );
    let result = evaluate_edit_program(&req).unwrap();
    assert_eq!(result.result_matrix, parent());
    assert_eq!(result.applied_edits, 2);
}

#[test]
fn digest_mismatch_is_rejected() {
    let mut req = request(vec![edit("e", 1.0, vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0])], vec![]);
    req.parent_digest = "sha256:0000000000000000000000000000000000000000000000000000000000000000".into();
    let error = evaluate_edit_program(&req).unwrap_err();
    assert_eq!(error.kind, "digest");
}

#[test]
fn shape_and_id_errors_are_structured() {
    let mut req = request(vec![edit("e", 1.0, vec![1.0, 0.0], vec![1.0, 0.0, 0.0])], vec![]);
    assert_eq!(evaluate_edit_program(&req).unwrap_err().kind, "shape");
    req = request(vec![edit("dup", 1.0, vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0]),
                       edit("dup", 1.0, vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0])], vec![]);
    assert_eq!(evaluate_edit_program(&req).unwrap_err().kind, "program");
    req = request(vec![], vec![]);
    assert_eq!(evaluate_edit_program(&req).unwrap_err().kind, "program");
}

#[test]
fn check_kernel_recomputes_and_detects_tampering() {
    let req = request(vec![edit("e", 2.0, vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0])], vec![]);
    let result = evaluate_edit_program(&req).unwrap();
    assert!(edit_result_violations(&req, &result).is_empty());
    let mut tampered = result.clone();
    tampered.result_matrix[1] += 0.5;
    assert!(!edit_result_violations(&req, &tampered).is_empty());
    let mut authority_tamper = result.clone();
    authority_tamper.authority = "executed".into();
    assert!(edit_result_violations(&req, &authority_tamper).iter().any(|v| v.contains("proposal")));
    let mut inverse_tamper = result;
    inverse_tamper.inverse.edits[0].alpha = 99.0;
    assert!(edit_result_violations(&req, &inverse_tamper).iter().any(|v| v.contains("inverse")));
}

#[test]
fn drift_artifact_binds_both_digests() {
    let req = request(vec![edit("e", 1.0, vec![1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0])], vec![]);
    let result = evaluate_edit_program(&req).unwrap();
    let artifact = drift_artifact(&req, &result);
    assert_eq!(artifact.schema, crate::schema::SCHEMA_WEIGHT_EDIT_DRIFT);
    assert_eq!(artifact.parent_digest, result.parent_digest);
    assert_eq!(artifact.result_digest, result.result_digest);
    assert_eq!(artifact.certificates.len(), 1);
}

#[test]
fn rollback_anchor_mismatch_is_rejected() {
    // 逆程序锚定结果摘要；拿父矩阵冒充结果去回滚必须被拒。
    let req = request(vec![edit("e", 1.0, vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0])], vec![]);
    let forward = evaluate_edit_program(&req).unwrap();
    let wrong = forward.inverse.to_request(parent(), 3, 3);
    let error = evaluate_edit_program(&wrong).unwrap_err();
    assert_eq!(error.kind, "digest");
}

#[test]
fn result_schema_id_is_stable() {
    let req = request(vec![edit("e", 1.0, vec![1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0])], vec![]);
    let result = evaluate_edit_program(&req).unwrap();
    assert_eq!(result.schema, SCHEMA_WEIGHT_EDIT_RESULT);
    assert_eq!(result.inverse.schema, crate::schema::SCHEMA_WEIGHT_EDIT_PROGRAM);
}