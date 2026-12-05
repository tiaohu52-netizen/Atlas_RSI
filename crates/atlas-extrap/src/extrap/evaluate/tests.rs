//! `evaluate_rope_extrapolation` 的拉伸统计：空频谱必须 fail-closed。

use super::*;

#[test]
fn empty_spectrum_is_undetermined_not_default_stretch() {
    // 红态表征：空频谱当前被折成首/末 = 1.0、最小 = +∞、最大 = 0.0、几何平均 = NaN。
    match stretch_stats(&[]) {
        Err(ExtrapError::Undetermined(reason)) => {
            assert!(reason.contains("degenerate_spectrum"), "{reason}");
        }
        Err(other) => panic!("空频谱必须产出 Undetermined，得到 {other:?}"),
        Ok(stats) => panic!(
            "空频谱必须产出 Undetermined，得到 first={} last={} min={} max={} geo={}",
            stats.stretch_first,
            stats.stretch_last,
            stats.stretch_min,
            stats.stretch_max,
            stats.geo_mean
        ),
    }
}

#[test]
fn non_empty_spectrum_reports_stretch_stats() {
    let stats = stretch_stats(&[2.0, 4.0]).expect("stats");
    assert!((stats.stretch_first - 2.0).abs() < 1e-12);
    assert!((stats.stretch_last - 4.0).abs() < 1e-12);
    assert!((stats.stretch_min - 2.0).abs() < 1e-12);
    assert!((stats.stretch_max - 4.0).abs() < 1e-12);
    assert!((stats.geo_mean - 8.0f64.sqrt()).abs() < 1e-12);
}
