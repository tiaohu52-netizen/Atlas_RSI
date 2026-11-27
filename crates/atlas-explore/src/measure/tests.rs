use super::*;

/// 逐位对账：消费 `atlas.estimator_mean` 之后，结果必须与旧定义
/// `sum / n` **完全一致**（不是「容差内接近」）。
#[test]
fn mean_consumes_the_shipped_formula_and_keeps_the_same_value() {
    for values in [
        vec![0.1f64, 0.2, 0.3, 0.7],
        vec![1.0, 2.0, 3.0, 4.0],
        vec![-1.5, 0.0, 2.5],
        vec![42.0],
    ] {
        let expected = values.iter().sum::<f64>() / values.len() as f64;
        assert_eq!(mean_of(&values), expected, "{values:?}");
    }
}

/// 空样本是「没有可平均的读数」，返回 NaN 是既有语义，不是补一个 0。
#[test]
fn empty_mean_is_nan_not_a_fake_zero() {
    assert!(mean_of(&[]).is_nan());
}

/// 逐元素相减与比值也消费公式库：结果必须与旧定义逐位一致。
#[test]
fn sub_and_ratio_consume_the_shipped_formulas() {
    let left = vec![1.0f64, 2.0, 4.0];
    let right = vec![0.5f64, 1.0, 2.0];
    let expected: Vec<f64> = left.iter().zip(right.iter()).map(|(x, y)| x - y).collect();
    assert_eq!(sub_vectors(&left, &right), expected);
    assert_eq!(sub_scalar(1.5, 0.5), 1.0);
    assert_eq!(ratio_of(2.0, 4.0), 0.5);
    assert_eq!(ratio_of(1.0, 1.0), 1.0);
}

/// 公式缺失必须显式失败：公式库是算术的唯一来源，不能悄悄回 NaN。
#[test]
fn a_missing_formula_would_be_a_configuration_error() {
    assert!(atlas_formula::library().get("estimator_mean").is_some(),
            "estimator_mean 必须随二进制分发，否则消费方无处可调");
}
