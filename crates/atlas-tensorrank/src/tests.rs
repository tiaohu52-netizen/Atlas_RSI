//! K15 接入测试：闭式参照全部手算（CP 秩上界），独立于被测实现。

use serde_json::json;

use crate::tensorrank::*;

#[test]
fn cp_rank_upper_bound_matches_hand_value() {
    // 2×3×4：min(3·4, 2·4, 2·3) = min(12, 8, 6) = 6。
    assert_eq!(cp_rank_upper_bound(&[2, 3, 4]).unwrap(), 6);
    // 3×3：min(3, 3) = 3。
    assert_eq!(cp_rank_upper_bound(&[3, 3]).unwrap(), 3);
    assert_eq!(multilinear_rank_bounds(&[2, 3, 4]), vec![2, 3, 4]);
    match cp_rank_upper_bound(&[3]) {
        Err(TensorRankError::Undetermined(reason)) => {
            assert!(reason.contains("dims_too_few"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn nogo_semantics_are_honest() {
    let reading = evaluate_tensorrank(
        &serde_json::from_value(json!({"dims": [2, 3, 4]})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.cp_rank_upper_bound, 6);
    assert_eq!(reading.eckart_young_optimal, false);
    assert_eq!(reading.tensor_rank_nphard, true);

    let reading = evaluate_tensorrank(
        &serde_json::from_value(json!({"dims": [2, 3, 4], "request_cp_rank": true})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert!(reading.reason.unwrap().contains("tensor_rank_nphard"));

    let reading = evaluate_tensorrank(
        &serde_json::from_value(json!({"dims": [2, 3, 4], "request_border_rank": true})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
}
