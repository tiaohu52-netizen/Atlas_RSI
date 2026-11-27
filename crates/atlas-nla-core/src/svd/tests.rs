use super::*;

#[test]
fn diagonal_scale_extremes_survive() {
    let svd = singular_values(&[1e200, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-200], 3, 3)
        .expect("diagonal kernel");
    assert_eq!(svd.kernel, "exact_diagonal");
    assert_eq!(svd.values, vec![1e200, 1.0, 1e-200]);
}

#[test]
fn transpose_preserves_singular_values() {
    let matrix = vec![3.0, 0.0, 4.0, 1.0, 2.0, 2.0];
    let direct = singular_values(&matrix, 2, 3).unwrap();
    let mut transposed = vec![0.0; 6];
    for i in 0..2 {
        for j in 0..3 {
            transposed[j * 2 + i] = matrix[i * 3 + j];
        }
    }
    let flipped = singular_values(&transposed, 3, 2).unwrap();
    for (left, right) in direct.values.iter().zip(flipped.values.iter()) {
        assert!((left - right).abs() < 1e-12, "{:?}", direct.values);
    }
}

#[test]
fn global_scale_preserves_singular_values_without_overflow() {
    let matrix = [3.0, 0.0, 4.0, 1.0, 2.0, 2.0];
    let direct = singular_values(&matrix, 2, 3).unwrap();
    for scale in [1e-200, 1e200] {
        let scaled: Vec<f64> = matrix.iter().map(|value| value * scale).collect();
        let out = singular_values(&scaled, 2, 3).unwrap();
        assert_eq!(out.kernel, "jacobi");
        for (base, value) in direct.values.iter().zip(out.values.iter()) {
            let expected = base * scale;
            assert!(
                (value - expected).abs() / expected.abs() < 1e-12,
                "scale {scale}: {:?} vs {:?}",
                out.values,
                direct.values
            );
        }
    }
}

#[test]
fn exhausted_sweep_budget_is_named_not_converged() {
    let error = singular_values_jacobi(&[1.0, 2.0, 3.0, 4.0], 2, 2, 0).unwrap_err();
    assert_eq!(error, SvdError::NotConverged { rows: 2, cols: 2 });
    assert!(error.to_string().contains("not_converged"));
}

#[test]
fn non_symmetric_2x2_matches_closed_form() {
    // [[1,1],[0,1]]：σ² 是 AᵀA=[[1,1],[1,2]] 的特征值 (3±√5)/2。
    let sqrt5 = 5.0f64.sqrt();
    let expected = [
        ((3.0 + sqrt5) / 2.0).sqrt(),
        ((3.0 - sqrt5) / 2.0).sqrt(),
    ];
    let svd = singular_values(&[1.0, 1.0, 0.0, 1.0], 2, 2).unwrap();
    for (value, expected) in svd.values.iter().zip(expected.iter()) {
        assert!(
            (value - expected).abs() / expected < 1e-12,
            "{:?} vs {expected}",
            svd.values
        );
    }
}

fn reconstruct(svd: &SvdVectors, rows: usize, cols: usize, rank: usize) -> Vec<f64> {
    let kfull = svd.values.len();
    let k = rank.min(kfull);
    let mut out = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            let mut acc = 0.0;
            for r in 0..k {
                acc += svd.left[i * kfull + r] * svd.values[r] * svd.right[j * kfull + r];
            }
            out[i * cols + j] = acc;
        }
    }
    out
}

fn rel_frobenius(original: &[f64], approx: &[f64]) -> f64 {
    let err: f64 = original.iter().zip(approx).map(|(a, b)| (a - b) * (a - b)).sum();
    let energy: f64 = original.iter().map(|a| a * a).sum();
    (err / energy).sqrt()
}

/// 含向量 SVD：两朝向全秩重建到机器精度，奇异值与只读内核互证，U/V 正交归一。
#[test]
fn svd_vectors_reconstruct_both_orientations_and_match_values_kernel() {
    for (matrix, rows, cols) in [
        (vec![3.0, 0.0, 4.0, 1.0, 2.0, 2.0], 2usize, 3usize), // 宽（转置路径）
        (vec![3.0, 1.0, 0.0, 2.0, 4.0, 2.0], 3, 2),           // 高
        (vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0], 3, 3),
    ] {
        let svd = svd_vectors(&matrix, rows, cols).expect("向量 SVD");
        let k = rows.min(cols);
        assert_eq!(svd.values.len(), k);
        assert_eq!(svd.left.len(), rows * k);
        assert_eq!(svd.right.len(), cols * k);
        // 全秩重建。
        let full = reconstruct(&svd, rows, cols, k);
        assert!(rel_frobenius(&matrix, &full) < 1e-10, "{rows}x{cols} 重建失败");
        // 与只读内核互证（两份独立实现同一数学）。
        let values_only = singular_values(&matrix, rows, cols).unwrap();
        for (a, b) in svd.values.iter().zip(values_only.values.iter()) {
            assert!((a - b).abs() / b.max(1e-300) < 1e-10, "{:?} vs {:?}", svd.values, values_only.values);
        }
        // UᵀU ≈ I_k。
        for p in 0..k {
            for q in 0..k {
                let dot: f64 = (0..rows).map(|i| svd.left[i * k + p] * svd.left[i * k + q]).sum();
                let expect = if p == q { 1.0 } else { 0.0 };
                assert!((dot - expect).abs() < 1e-10, "U 正交归一失败 ({p},{q})={dot}");
            }
        }
        // VᵀV ≈ I_k。
        for p in 0..k {
            for q in 0..k {
                let dot: f64 = (0..cols).map(|j| svd.right[j * k + p] * svd.right[j * k + q]).sum();
                let expect = if p == q { 1.0 } else { 0.0 };
                assert!((dot - expect).abs() < 1e-10, "V 正交归一失败 ({p},{q})={dot}");
            }
        }
    }
}

/// Eckart–Young 定理：秩 r 截断的相对 Frobenius 误差 = √(Σ_{i>r}σᵢ²)/√(Σσᵢ²)。
/// 这是独立于实现的数学真值，判别截断重建是否真的最优低秩近似。
#[test]
fn truncated_svd_error_matches_eckart_young() {
    let matrix = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 1.0, 0.0, 2.0];
    let (rows, cols) = (4usize, 3usize);
    let svd = svd_vectors(&matrix, rows, cols).unwrap();
    let total: f64 = svd.values.iter().map(|s| s * s).sum();
    for rank in 1..=rows.min(cols) {
        let approx = reconstruct(&svd, rows, cols, rank);
        let actual = rel_frobenius(&matrix, &approx);
        let discarded: f64 = svd.values[rank..].iter().map(|s| s * s).sum();
        let expected = (discarded / total).sqrt();
        assert!(
            (actual - expected).abs() < 1e-9,
            "rank {rank}: 实际 {actual} vs Eckart–Young {expected}"
        );
    }
}

/// 零矩阵：S=0，重建仍为 0，不 panic。
#[test]
fn svd_vectors_zero_matrix_reconstructs_zero() {
    let svd = svd_vectors(&[0.0; 6], 2, 3).unwrap();
    assert!(svd.values.iter().all(|&s| s == 0.0));
    let approx = reconstruct(&svd, 2, 3, 2);
    assert!(approx.iter().all(|&v| v == 0.0));
}

/// 回归：近简并谱（块对角含重复块）的 Jacobi 在 eps 级判据下振荡，曾 NotConverged。
/// 12×12 = diag(B,B,B,B)，B=[[2,1,0],[1,2,1],[0,1,2]] 对称正定，奇异值=特征值
/// {2+√2, 2, 2-√2}，各 4 重。独立真值由解析特征值给出，验证收敛回退接受正确读数。
#[test]
fn degenerate_block_spectrum_converges_to_analytic_truth() {
    let b = [2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0];
    let n = 12;
    let mut a = vec![0.0; n * n];
    for block in 0..4 {
        for i in 0..3 {
            for j in 0..3 {
                a[(block * 3 + i) * n + (block * 3 + j)] = b[i * 3 + j];
            }
        }
    }
    let svd = singular_values(&a, n, n).expect("简并块谱应收敛（回退接受可忽略 off-diagonal）");
    let root2 = 2.0f64.sqrt();
    let mut expected = vec![2.0 + root2, 2.0, 2.0 - root2]
        .into_iter()
        .cycle()
        .take(12)
        .collect::<Vec<_>>();
    // 上面 cycle 给出 [2+√2,2,2-√2]×4，需排序为降序与 kernel 一致。
    expected.sort_by(|x, y| y.partial_cmp(x).unwrap());
    assert_eq!(svd.values.len(), 12);
    for (got, want) in svd.values.iter().zip(expected.iter()) {
        assert!((got - want).abs() < 1e-8, "简并谱 {:?} vs 解析 {:?}", svd.values, expected);
    }
}
