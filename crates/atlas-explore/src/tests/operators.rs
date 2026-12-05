//! 差分算子：delta / 二阶差 / 相对变化 / 符号一致性 / 秩判定。

use crate::{delta, delta_delta, relative_change, sign_consistency, ExploreError, Rank};

use super::fixtures::sample_readout;

// -----------------------------------------------------------------------
// 差分算子
// -----------------------------------------------------------------------

#[test]
fn delta_over_vector_matrix_and_tensor3() {
    let vector_a = sample_readout("k", "pool", vec![1.0, 2.0, 3.0]);
    let vector_b = sample_readout("k", "pool", vec![4.0, 6.0, 8.0]);
    let vector_delta = delta(&vector_a, &vector_b).expect("向量可相减");
    assert_eq!(vector_delta.values, vec![3.0, 4.0, 5.0]);
    assert_eq!(vector_delta.rank, Rank::Vector);

    let mut matrix_a = vector_a.clone();
    matrix_a.shape = vec![2, 2];
    matrix_a.values = vec![1.0, 2.0, 3.0, 4.0];
    let mut matrix_b = matrix_a.clone();
    matrix_b.values = vec![2.0, 4.0, 6.0, 8.0];
    let matrix_delta = delta(&matrix_a, &matrix_b).expect("矩阵可相减");
    assert_eq!(matrix_delta.values, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(matrix_delta.rank, Rank::Matrix);

    let mut tensor_a = matrix_a.clone();
    tensor_a.shape = vec![2, 2, 2];
    tensor_a.values = (0..8).map(|n| n as f64).collect();
    let mut tensor_b = tensor_a.clone();
    tensor_b.values = (0..8).map(|n| (n + 1) as f64).collect();
    let tensor_delta = delta(&tensor_a, &tensor_b).expect("3D 可相减");
    assert_eq!(tensor_delta.values, vec![1.0; 8]);
    assert_eq!(tensor_delta.rank, Rank::Tensor3);
}

#[test]
fn delta_refuses_shape_mismatch() {
    let a = sample_readout("k", "pool", vec![1.0, 2.0]);
    let b = sample_readout("k", "pool", vec![1.0, 2.0, 3.0]);
    assert!(matches!(
        delta(&a, &b),
        Err(ExploreError::ShapeMismatch { .. })
    ));
}

#[test]
fn delta_refuses_key_mismatch() {
    let a = sample_readout("k1", "pool", vec![1.0]);
    let b = sample_readout("k2", "pool", vec![2.0]);
    assert!(matches!(
        delta(&a, &b),
        Err(ExploreError::KeyMismatch { .. })
    ));
}

#[test]
fn rank_beyond_three_is_refused() {
    let shape = vec![2, 2, 2, 2];
    assert!(matches!(
        Rank::of_shape(&shape),
        Err(ExploreError::UnsupportedRank { rank: 4 })
    ));
}

#[test]
fn delta_delta_is_the_interaction_term() {
    let a = sample_readout("k", "pool", vec![0.0]);
    let b = sample_readout("k", "pool", vec![2.0]);
    let c = sample_readout("k", "pool", vec![6.0]);
    let first = delta(&a, &b).expect("可相减");
    let second = delta(&b, &c).expect("可相减");
    let interaction = delta_delta(&first, &second).expect("可求二阶差");
    // (6-2) - (2-0) = 2
    assert_eq!(interaction.values, vec![2.0]);
}

#[test]
fn relative_change_marks_zero_base_as_none() {
    let base = sample_readout("k", "pool", vec![0.0, 4.0]);
    let other = sample_readout("k", "pool", vec![1.0, 6.0]);
    let change = relative_change(&base, &other).expect("可算相对变化");
    assert_eq!(change.values[0], None, "基数为 0 不得出现 Inf");
    assert_eq!(change.values[1], Some(0.5));
}

#[test]
fn sign_consistency_counts_agreement() {
    let a = sample_readout("k", "pool", vec![1.0]);
    let b = sample_readout("k", "pool", vec![3.0]);
    let c = sample_readout("k", "pool", vec![5.0]);
    let up = delta(&a, &b).expect("可相减");
    let up2 = delta(&b, &c).expect("可相减");
    let down = delta(&b, &a).expect("可相减");
    let same = sign_consistency(&[&up, &up2]).expect("可算一致性");
    assert_eq!(same.agreement_ratio(), 1.0, "同向应算一致");
    assert_eq!(same.n_unanimous, 1);
    let mixed = sign_consistency(&[&up, &down]).expect("可算一致性");
    assert_eq!(mixed.agreement_ratio(), 0.0, "反向不算一致");
    assert_eq!(mixed.n_positive, 1);
    assert_eq!(mixed.n_negative, 1);
}

