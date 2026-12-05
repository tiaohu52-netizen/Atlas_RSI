//! K93 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::tensorid::*;

/// Kruskal 只是充分条件：Σk 不足 2R+(N−1) 时不能断言不可辨识。
#[test]
fn kruskal_condition_not_met_stays_undetermined() {
    let reading = evaluate_tensorid(
        &serde_json::from_value(json!({"n": 1, "dims": [2,3,4], "cp_rank": 2, "krank_sum": 5})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.identifiable, None);
    assert_eq!(reading.status, "undetermined");
    assert!(reading.reason.as_deref().unwrap_or("").contains("kruskal_condition_not_met"));
}

/// 缺 CP 秩、Σk 超出 Σd、或 R 超过秩上界：都不产出可辨识结论。
#[test]
fn kruskal_inputs_are_bounded_and_rank_required() {
    let missing_rank = evaluate_tensorid(
        &serde_json::from_value(json!({"n": 1, "dims": [2,3,4], "krank_sum": 6})).unwrap(),
    )
    .unwrap();
    assert_eq!(missing_rank.status, "undetermined");
    assert!(missing_rank.reason.as_deref().unwrap_or("").contains("cp_rank_absent"));

    let oversized_sum = evaluate_tensorid(
        &serde_json::from_value(json!({"n": 1, "dims": [2,3,4], "cp_rank": 2, "krank_sum": 10})).unwrap(),
    )
    .unwrap();
    assert_eq!(oversized_sum.status, "undetermined");
    assert!(oversized_sum.reason.as_deref().unwrap_or("").contains("exceeds_dims"));

    let oversized_rank = evaluate_tensorid(
        &serde_json::from_value(json!({"n": 1, "dims": [2,3,4], "cp_rank": 7, "krank_sum": 9})).unwrap(),
    )
    .unwrap();
    assert_eq!(oversized_rank.status, "undetermined");
    assert!(oversized_rank.reason.as_deref().unwrap_or("").contains("cp_rank_above_bound"));
}

/// CP 秩上界是任意模数的向量归约；这里锁定它与 3 模公式行一致，
/// 并证明 4 模仍可表达（迁到 3 模标量签名会缩窄语义）。
#[test]
fn cp_bound_stays_an_n_mode_reduction() {
    assert_eq!(cp_rank_upper_bound(&[2, 3, 4]).unwrap(), 6);
    assert_eq!(cp_rank_upper_bound(&[3, 3]).unwrap(), 3);
    // 4 模：total = 2·3·4·5 = 120，逐模商 60/40/30/24 ⇒ min 24。
    assert_eq!(cp_rank_upper_bound(&[2, 3, 4, 5]).unwrap(), 24);
    let lib = library();
    let three_mode = match lib
        .eval(
            "tensorid_cp_bound",
            &[Value::Scalar(2.0), Value::Scalar(3.0), Value::Scalar(4.0)],
        )
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("tensorid_cp_bound 应返回标量，得到 {other:?}"),
    };
    assert_eq!(cp_rank_upper_bound(&[2, 3, 4]).unwrap() as f64, three_mode);
    assert!(matches!(
        cp_rank_upper_bound(&[3]),
        Err(TensorIdError::Undetermined(_))
    ));
    assert!(matches!(
        cp_rank_upper_bound(&[2, 0, 4]),
        Err(TensorIdError::Undetermined(_))
    ));
}
