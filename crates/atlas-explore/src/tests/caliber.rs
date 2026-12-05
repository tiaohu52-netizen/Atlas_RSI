//! 口径闸：行集 / 估计器 / 采样数任一不同都不得相减。

use crate::{delta, ExploreError};

use super::fixtures::sample_readout;

// -----------------------------------------------------------------------
// 负例 1：口径不兼容被拒（EXPLORE §3 验收 1）
// -----------------------------------------------------------------------

#[test]
fn caliber_mismatch_rowset_is_refused() {
    let a = sample_readout("inner.eff_rank", "pool_compliant", vec![1.0, 2.0]);
    let b = sample_readout("inner.eff_rank", "FINAL3", vec![3.0, 4.0]);
    let error = delta(&a, &b).expect_err("行集不同必须拒绝");
    let message = error.to_string();
    assert!(
        message.contains("行集不同（pool_compliant vs FINAL3）"),
        "错误信息要指名行集：{message}"
    );
    assert!(
        message.contains("不可相减"),
        "错误信息要说清不可相减：{message}"
    );
    assert!(
        matches!(error, ExploreError::CaliberMismatch { .. }),
        "应是口径不兼容错误：{message}"
    );
}

#[test]
fn caliber_mismatch_estimator_is_refused() {
    let mut a = sample_readout("inner.eff_rank", "pool_compliant", vec![1.0]);
    let mut b = sample_readout("inner.eff_rank", "pool_compliant", vec![2.0]);
    a.caliber.estimator = "atlas_forward.run_row".to_string();
    b.caliber.estimator = "atlas_forward.run_batch".to_string();
    assert!(matches!(
        delta(&a, &b),
        Err(ExploreError::CaliberMismatch { .. })
    ));
}

#[test]
fn caliber_mismatch_n_is_refused() {
    let a = sample_readout("inner.eff_rank", "pool_compliant", vec![1.0]);
    let mut b = sample_readout("inner.eff_rank", "pool_compliant", vec![2.0]);
    b.caliber.n = 64;
    assert!(matches!(
        delta(&a, &b),
        Err(ExploreError::CaliberMismatch { .. })
    ));
}

