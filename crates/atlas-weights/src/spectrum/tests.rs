use super::*;

fn req(matrix: Vec<f64>, rows: usize, cols: usize) -> SpectralRequest {
    SpectralRequest { matrix, rows, cols, relative_tolerance: 1e-12, entropy_floor: 1e-15, top_k: 1 }
}

#[test]
fn diagonal_matrix_spectrum_and_metrics() {
    let out = analyze_spectrum(&req(vec![3.0, 0.0, 0.0, 2.0], 2, 2)).unwrap();
    assert!((out.singular_values[0] - 3.0).abs() < 1e-12);
    assert!((out.singular_values[1] - 2.0).abs() < 1e-12);
    assert_eq!(out.kernel, "exact_diagonal");
    assert!((out.metrics.iter().find(|m| m.name == "frobenius_norm").unwrap().value.unwrap() - 13.0f64.sqrt()).abs() < 1e-12);
}

#[test]
fn pathological_full_rank_2x2_keeps_small_singular_value() {
    // diag(1, 1e-9)：旧闭式 trace²−4det² 灾难性相消会把 σ₂ 抹成 0（静默降秩）；
    // 单侧 Jacobi 不构造 AᵀA，列范数直接给出 [1, 1e-9]，数值秩必须为 2。
    let out = analyze_spectrum(&req(vec![1.0, 0.0, 0.0, 1e-9], 2, 2)).unwrap();
    assert_eq!(out.kernel, "exact_diagonal");
    assert!((out.singular_values[0] - 1.0).abs() < 1e-12);
    assert!((out.singular_values[1] - 1e-9).abs() < 1e-18);
    assert_eq!(
        out.metrics.iter().find(|m| m.name == "numerical_rank").unwrap().value,
        Some(2.0)
    );
}

#[test]
fn rotated_pathological_2x2_matches_direct_spectrum() {
    // 左右正交旋转夹住病态对角阵：不依赖矩阵已对角化，奇异值与对角情形一致。
    let (c, s) = (0.6f64, 0.8f64);
    let (d0, d1) = (1.0f64, 1e-9f64);
    let a00 = c * c * d0 + s * s * d1;
    let a01 = c * s * d0 - c * s * d1;
    let a10 = c * s * d0 - c * s * d1;
    let a11 = s * s * d0 + c * c * d1;
    let out = analyze_spectrum(&req(vec![a00, a01, a10, a11], 2, 2)).unwrap();
    assert!((out.singular_values[0] - 1.0).abs() < 1e-9);
    assert!((out.singular_values[1] - 1e-9).abs() < 1e-13);
}

#[test]
fn zero_spectrum_is_not_replaced_with_zero_derived_metrics() {
    let out = analyze_spectrum(&req(vec![0.0, 0.0, 0.0, 0.0], 2, 2)).unwrap();
    assert_eq!(out.metrics.iter().find(|m| m.name == "effective_rank").unwrap().value, None);
    assert_eq!(out.metrics.iter().find(|m| m.name == "stable_rank").unwrap().value, None);
    assert_eq!(out.metrics.iter().find(|m| m.name == "numerical_rank").unwrap().value, Some(0.0));
}

#[test]
fn jacobi_matches_closed_form_spectrum() {
    // [[1,2],[2,1]]：AᵀA 的特征值 9,1 ⇒ 奇异值 3,1。
    let out = analyze_spectrum(&req(vec![1.0, 2.0, 2.0, 1.0], 2, 2)).unwrap();
    assert!((out.singular_values[0] - 3.0).abs() < 1e-12);
    assert!((out.singular_values[1] - 1.0).abs() < 1e-12);

    // [[1,1],[0,1]]：奇异值 = sqrt((3±sqrt5)/2)。
    let out = analyze_spectrum(&req(vec![1.0, 1.0, 0.0, 1.0], 2, 2)).unwrap();
    let phi = (3.0 + 5.0f64.sqrt()) / 2.0;
    assert!((out.singular_values[0] - phi.sqrt()).abs() < 1e-12);

    // 3x3 对角：闭式 [5,2,1]。
    let out = analyze_spectrum(&req(vec![5.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0], 3, 3)).unwrap();
    assert_eq!(out.singular_values, vec![5.0, 2.0, 1.0]);
    assert_eq!(out.kernel, "exact_diagonal");
}

#[test]
fn jacobi_handles_rectangular_and_larger_matrices() {
    // 3x2 的单位阵：奇异值 [1,1]。
    let out = analyze_spectrum(&req(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 3, 2)).unwrap();
    assert!((out.singular_values[0] - 1.0).abs() < 1e-12);
    assert!((out.singular_values[1] - 1.0).abs() < 1e-12);

    // 2x3（转置路径）：奇异值 [1,1]。
    let out = analyze_spectrum(&req(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 2, 3)).unwrap();
    assert!((out.singular_values[0] - 1.0).abs() < 1e-12);
    assert!((out.singular_values[1] - 1.0).abs() < 1e-12);

    // 16x16 对角：奇异值 = 16..1（虚构模型权重的最小尺寸）。
    let mut matrix = vec![0.0; 256];
    for i in 0..16 {
        matrix[i * 16 + i] = (16 - i) as f64;
    }
    let out = analyze_spectrum(&req(matrix, 16, 16)).unwrap();
    for (i, value) in out.singular_values.iter().enumerate() {
        assert!((*value - (16 - i) as f64).abs() < 1e-9, "sigma{}={}", i, value);
    }
}

#[test]
fn oversized_matrices_still_require_an_explicit_backend() {
    let big = MAX_EXACT_SVD_DIM + 1;
    assert!(matches!(
        analyze_spectrum(&req(vec![0.0; big * big], big, big)),
        Err(SpectralError::NeedsBackend { rows, cols }) if rows == big && cols == big
    ));
}

#[test]
fn elongated_matrices_within_the_extent_use_the_exact_kernel() {
    // 虚构模型 down_proj 的形状：96×48（mlp_ratio=2、d_model=48）。
    // 对角嵌入 [3,2] ⇒ 奇异值 [3,2,0,...]，Frobenius = sqrt(13)。
    let (rows, cols) = (96, 48);
    let mut matrix = vec![0.0; rows * cols];
    matrix[0] = 3.0;
    matrix[1 * cols + 1] = 2.0;
    let out = analyze_spectrum(&req(matrix.clone(), rows, cols)).unwrap();
    assert_eq!(out.kernel, "exact_diagonal");
    assert_eq!(out.singular_values.len(), cols);
    assert!((out.singular_values[0] - 3.0).abs() < 1e-9);
    assert!((out.singular_values[1] - 2.0).abs() < 1e-9);
    assert!(out.singular_values[2..].iter().all(|value| value.abs() < 1e-9));
    let frobenius = out.metrics.iter().find(|m| m.name == "frobenius_norm").unwrap().value.unwrap();
    assert!((frobenius - 13.0f64.sqrt()).abs() < 1e-9);

    // 转置路径：48×96 必须给出同一组奇异值。
    let mut transposed = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            transposed[j * rows + i] = matrix[i * cols + j];
        }
    }
    let out = analyze_spectrum(&req(transposed, cols, rows)).unwrap();
    assert_eq!(out.kernel, "exact_diagonal");
    assert!((out.singular_values[0] - 3.0).abs() < 1e-9);
    assert!((out.singular_values[1] - 2.0).abs() < 1e-9);
}

#[test]
fn extent_beyond_the_long_side_bound_requests_a_backend() {
    let (rows, cols) = (MAX_EXACT_SVD_EXTENT + 1, 8);
    assert!(matches!(
        analyze_spectrum(&req(vec![0.0; rows * cols], rows, cols)),
        Err(SpectralError::NeedsBackend { rows: r, cols: c }) if r == rows && c == cols
    ));
}

/// `diag(1e±200)`：平方会溢出/下溢，对角短路直接取 |对角元|，三个奇异值都必须保留。
#[test]
fn extreme_diagonal_scale_keeps_every_singular_value() {
    let out = analyze_spectrum(&req(
        vec![1e200, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-200],
        3,
        3,
    ))
    .unwrap();
    assert_eq!(out.kernel, "exact_diagonal");
    assert!((out.singular_values[0] - 1e200).abs() / 1e200 < 1e-12);
    assert!((out.singular_values[1] - 1.0).abs() < 1e-12);
    assert!((out.singular_values[2] - 1e-200).abs() / 1e-200 < 1e-12);
}

/// 非对角 1e200 量级：未做尺度预处理时 `alpha += ap*ap` 会溢出，旋转系数变 NaN。
#[test]
fn global_scaling_prevents_overflow_in_the_rotation_path() {
    let big = 1e200f64;
    let out = analyze_spectrum(&req(vec![big, big, 0.0, big], 2, 2)).unwrap();
    assert_eq!(out.kernel, "jacobi");
    let phi = (1.0 + 5.0f64.sqrt()) / 2.0;
    assert!((out.singular_values[0] / big - phi).abs() < 1e-9, "{:?}", out.singular_values);
    assert!(
        (out.singular_values[1] / big - 1.0 / phi).abs() < 1e-9,
        "{:?}",
        out.singular_values
    );
}

#[test]
fn non_finite_matrix_is_rejected_before_any_kernel() {
    let mut request = req(vec![1.0, 0.0, 0.0, 1.0], 2, 2);
    request.matrix[0] = f64::NAN;
    assert!(matches!(analyze_spectrum(&request), Err(SpectralError::NonFinite)));
}

/// 奇异矩阵的条件数是 ∞：不得作为 ready 读数返回，必须是 None + 具名原因。
#[test]
fn infinite_condition_number_is_not_a_ready_reading() {
    let out = analyze_spectrum(&req(vec![1.0, 0.0, 0.0, 0.0], 2, 2)).unwrap();
    let condition = out
        .metrics
        .iter()
        .find(|metric| metric.name == "condition_number")
        .unwrap();
    assert_eq!(condition.value, None);
    assert_eq!(condition.status, "undetermined");
    assert!(
        condition.reason.as_deref().unwrap_or("").contains("non_finite"),
        "{:?}",
        condition.reason
    );
}

/// 极端尺度下 Frobenius 能量会溢出：同样不得把 inf 标成 ready。
#[test]
fn overflowed_metric_is_not_a_ready_reading() {
    let out = analyze_spectrum(&req(vec![1e200, 0.0, 0.0, 1e200], 2, 2)).unwrap();
    let frobenius = out
        .metrics
        .iter()
        .find(|metric| metric.name == "frobenius_norm")
        .unwrap();
    assert_eq!(frobenius.value, None);
    assert_eq!(frobenius.status, "undetermined");
}
