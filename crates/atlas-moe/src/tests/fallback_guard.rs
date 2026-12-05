//! 公式失败绝不回退手写算式：失败必须如实 `undetermined`。

use crate::moe::*;
#[test]
pub(super) fn formula_failure_never_falls_back_to_hand_arithmetic() {
    // 非有限负载：公式的 finite 闸拒绝，错误必须具名 formula_*，而不是回退手写算式。
    let err = load_stats(&[f64::NAN, 1.0], 2, 4.0).unwrap_err();
    assert!(matches!(err, MoeError::Undetermined(_)), "{err:?}");
    assert!(
        err.reason().contains("formula_moe_load_share_eval"),
        "{err:?}"
    );
    // 非有限容量因子：capacity 的域校验拒绝，三个口径一致。
    for convention in [
        CapacityConvention::PerExpertReal,
        CapacityConvention::PerExpertFloor,
        CapacityConvention::GlobalFloor,
    ] {
        assert!(matches!(
            capacity(f64::INFINITY, convention, 8.0, 2.0, 4.0),
            Err(MoeError::Undetermined(_))
        ));
    }
}
