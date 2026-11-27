use super::*;

#[test]
fn eigen_of_diagonal_sorts_desc() {
    let (vals, vecs) = sym_eigen(&[2.0, 0.0, 0.0, 5.0], 2).unwrap();
    assert!((vals[0] - 5.0).abs() < 1e-12);
    assert!((vals[1] - 2.0).abs() < 1e-12);
    // 第一列对应特征值 5，即 e2。
    assert!(vecs[1].abs() > 0.99);
}

#[test]
fn eigen_reconstructs_matrix() {
    let a = vec![4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
    let (vals, vecs) = sym_eigen(&a, 3).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let mut acc = 0.0;
            for k in 0..3 {
                acc += vecs[i * 3 + k] * vals[k] * vecs[j * 3 + k];
            }
            assert!((acc - a[i * 3 + j]).abs() < 1e-9, "{i},{j}: {acc}");
        }
    }
}

#[test]
fn singular_values_of_low_rank() {
    // 秩 1 的 3×2 矩阵：a = u vᵀ，奇异值 = ‖u‖‖v‖。
    let a = vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0];
    let sv = singular_values(&a, 3, 2).unwrap();
    // 精确：u=[1,2,3]，v=[1,2]，σ=‖u‖‖v‖=√70。
    assert!((sv[0] - 70.0f64.sqrt()).abs() < 1e-9);
    assert!(sv[1] < 1e-12);
}

#[test]
fn singular_values_wide_matrix() {
    let a = vec![3.0, 0.0, 0.0, 0.0, 4.0, 0.0];
    let sv = singular_values(&a, 2, 3).unwrap();
    assert_eq!(sv.len(), 2);
    assert!((sv[0] - 4.0).abs() < 1e-12);
    assert!((sv[1] - 3.0).abs() < 1e-12);
}

#[test]
fn matmul_matches_naive() {
    let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let c = matmul(&a, 2, 3, &b, 2);
    assert_eq!(c, vec![4.0, 5.0, 10.0, 11.0]);
}
