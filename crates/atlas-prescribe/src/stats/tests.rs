use super::*;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

#[test]
fn mean_and_stddev() {
    let xs = [1.0, 2.0, 3.0, 4.0];
    assert!(close(mean(&xs), 2.5));
    // 方差 = 5/3，样本标准差 = sqrt(5/3)
    assert!(close(stddev(&xs), (5.0f64 / 3.0).sqrt()));
    assert_eq!(stddev(&[7.0]), 0.0);
    assert!(mean(&[]).is_nan());
}

#[test]
fn quantiles_interpolate() {
    let xs = [1.0, 2.0, 3.0, 4.0];
    assert!(close(quantile(&xs, 0.5), 2.5));
    assert!(close(quantile(&xs, 0.0), 1.0));
    assert!(close(quantile(&xs, 1.0), 4.0));
    // q 截断
    assert!(close(quantile(&xs, 2.0), 4.0));
    assert!(quantile(&[], 0.5).is_nan());
}

#[test]
fn ranks_average_ties() {
    assert_eq!(rank(&[10.0, 20.0, 20.0, 30.0]), vec![1.0, 2.5, 2.5, 4.0]);
    assert_eq!(rank(&[5.0, 5.0, 5.0]), vec![2.0, 2.0, 2.0]);
    assert!(rank(&[]).is_empty());
}

#[test]
fn spearman_extremes() {
    let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
    let increasing = [10.0, 20.0, 30.0, 40.0, 50.0];
    let decreasing = [500.0, 400.0, 300.0, 200.0, 100.0];
    assert!(close(spearman(&xs, &increasing), 1.0));
    assert!(close(spearman(&xs, &decreasing), -1.0));
    // 全部并列 → 方差 0 → 约定 0
    assert_eq!(spearman(&xs, &[1.0; 5]), 0.0);
    assert!(spearman(&xs, &[1.0, 2.0]).is_nan());
}

#[test]
fn bootstrap_is_reproducible_and_covers_mean() {
    let xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let a = bootstrap_mean_interval(&xs, 1000, 0x4154_4C41);
    let b = bootstrap_mean_interval(&xs, 1000, 0x4154_4C41);
    assert_eq!(a, b);
    let m = mean(&xs);
    assert!(a[0] <= m && m <= a[1], "区间 {:?} 应包含均值 {}", a, m);
    assert!(a[0] < a[1]);
}
