use super::*;

fn input(left: Vec<Vec<f64>>, right: Vec<Vec<f64>>) -> ActivationComparisonInput {
    let ids = vec!["a".into(), "b".into(), "c".into()];
    ActivationComparisonInput {
        schema: SCHEMA_ACTIVATION_COMPARISON_INPUT.into(), left, right,
        row_alignment: RowAlignment { declaration: "same_sample_ids_same_order".into(), left_sample_ids: ids.clone(), right_sample_ids: ids },
        provenance: "caller_supplied_fixture".into(),
    }
}

#[test]
fn identical_and_scaled_matrices_have_unit_similarity() {
    let x = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![-1.0, -1.0]];
    let scaled = x.iter().map(|r| r.iter().map(|v| 3.0 * v).collect()).collect();
    let result = compare_activations(&input(x, scaled));
    // 恒等 / 缩放 ⇒ 相似度恰为 1 是数学事实；procrustes 走 Jacobi SVD 内核
    // （R7 起与 eig/compute/公式引擎同一份实现），逐位冻结旧内核的 1.0 是绑定
    // 实现不是绑定契约——断言 1±1e-10。判别力由正交对照（应 ≈0）与
    // InvalidInput / None 分支守住。
    let unit = |label: &str, value: Option<f64>| {
        let similarity = value.unwrap_or_else(|| panic!("{label} 缺相似度"));
        assert!(
            (similarity - 1.0).abs() <= 1e-10,
            "{label} 相似度应为 1±1e-10，得到 {similarity}"
        );
    };
    unit("linear_cka", result.linear_cka.similarity);
    unit("procrustes", result.procrustes.similarity);
}

#[test]
fn orthogonal_centered_features_have_zero_cka() {
    let result = compare_activations(&input(vec![vec![1.0], vec![-1.0], vec![0.0]], vec![vec![0.0], vec![0.0], vec![1.0]]));
    assert_eq!(result.linear_cka.similarity, Some(0.0));
    assert_eq!(result.linear_cka.statistic, Some(0.0));
}

#[test]
fn zero_variance_returns_none_not_zero() {
    let result = compare_activations(&input(vec![vec![2.0], vec![2.0], vec![2.0]], vec![vec![1.0], vec![0.0], vec![-1.0]]));
    assert_eq!(result.linear_cka.status, ComparisonStatus::ZeroVariance);
    assert_eq!(result.linear_cka.similarity, None);
}

#[test]
fn mismatched_sample_ids_are_rejected() {
    let mut input = input(vec![vec![1.0], vec![0.0], vec![-1.0]], vec![vec![1.0], vec![0.0], vec![-1.0]]);
    input.row_alignment.right_sample_ids.swap(0, 1);
    let result = compare_activations(&input);
    assert_eq!(result.linear_cka.status, ComparisonStatus::InvalidInput);
}

#[test]
fn rejects_ragged_and_non_finite_matrices() {
    let mut input = input(vec![vec![1.0, 0.0], vec![0.0], vec![-1.0, 1.0]], vec![vec![1.0], vec![0.0], vec![-1.0]]);
    assert_eq!(compare_activations(&input).linear_cka.status, ComparisonStatus::InvalidInput);
    input.left = vec![vec![1.0], vec![f64::NAN], vec![-1.0]];
    assert_eq!(compare_activations(&input).linear_cka.status, ComparisonStatus::InvalidInput);
}
