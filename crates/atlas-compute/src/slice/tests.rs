use super::*;
use serde_json::json;

#[test]
fn flatten_accepts_numbers_and_rectangular_arrays() {
    assert_eq!(
        flatten(&json!(2.5)).map(|(values, shape)| (values, shape)),
        Some((vec![2.5], Vec::new()))
    );
    assert_eq!(
        flatten(&json!([1, 2, 3])).map(|(values, shape)| (values, shape)),
        Some((vec![1.0, 2.0, 3.0], vec![3]))
    );
    assert_eq!(
        flatten(&json!([[1, 2], [3, 4]])).map(|(values, shape)| (values, shape)),
        Some((vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]))
    );
}

/// 锯齿数组与混合类型都没有确定的几何语义：拒绝，不猜。
#[test]
fn flatten_rejects_ragged_and_mixed_shapes() {
    assert!(flatten(&json!([[1, 2], [3]])).is_none());
    assert!(flatten(&json!([1, "x"])).is_none());
    assert!(flatten(&json!({"a": 1})).is_none());
}

#[test]
fn rebuild_round_trips_the_shape() {
    let (values, shape) = flatten(&json!([[1, 2], [3, 4]])).expect("flatten");
    let rebuilt = rebuild(&shape, &values).expect("rebuild");
    // 逐值比较而不是比 JSON 字面量：`1` 与 `1.0` 在 serde_json 里不相等，
    // 但它们在数值上没有区别，这里断言的是形状与数值都回来了。
    let (again, again_shape) = flatten(&rebuilt).expect("再展平");
    assert_eq!(again_shape, shape);
    assert_eq!(again, values);
}
