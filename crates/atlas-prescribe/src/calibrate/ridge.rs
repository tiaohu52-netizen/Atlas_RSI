//! 标准化空间里的岭回归与预测。
//!
//! 法方程用部分主元高斯消元求解；特征维度只有 10，不值得引入线性代数库。
//! 共线性剪枝只看特征矩阵、不看目标；λ 固定，不在 LOCO 上调。

use crate::calibrate::{CalibrateError, FeatureVector, FEATURE_NAMES};
use crate::stats;

/// 共线性剪枝阈值：|r| 超过它的后来特征被丢弃。
/// 只看特征矩阵、不看目标，也绝不在 LOCO 上调；λ 仍固定。
pub(crate) const COLLINEARITY_LIMIT: f64 = 0.85;

/// 按特征顺序选出低共线列；零方差列直接丢弃。
pub(crate) fn active_columns(x: &[Vec<f64>]) -> Vec<usize> {
    let p = x.first().map(Vec::len).unwrap_or(0);
    if x.is_empty() {
        return Vec::new();
    }
    let n = x.len() as f64;
    let means: Vec<f64> = (0..p)
        .map(|j| x.iter().map(|r| r[j]).sum::<f64>() / n)
        .collect();
    let mut keep: Vec<usize> = Vec::new();
    for j in 0..p {
        let vj: f64 = x.iter().map(|r| (r[j] - means[j]).powi(2)).sum();
        if vj <= 1e-24 {
            continue;
        }
        let ok = keep.iter().all(|&k| {
            let vk: f64 = x.iter().map(|r| (r[k] - means[k]).powi(2)).sum();
            let cov: f64 = x
                .iter()
                .map(|r| (r[j] - means[j]) * (r[k] - means[k]))
                .sum();
            (cov / (vj.sqrt() * vk.sqrt())).abs() <= COLLINEARITY_LIMIT
        });
        if ok {
            keep.push(j);
        }
    }
    keep
}

/// 在选定列上拟合标准化岭回归。
///
/// 返回 `(means, stds, intercept, weights)`；`means/stds` 只对应 `active` 列。
#[allow(clippy::type_complexity)]
pub(crate) fn ridge(
    x: &[Vec<f64>],
    y: &[f64],
    active: &[usize],
    lambda: f64,
) -> Result<(Vec<f64>, Vec<f64>, f64, Vec<f64>), CalibrateError> {
    let n = x.len();
    let p = active.len();
    if n == 0 || p == 0 {
        return Err(CalibrateError::NotEnough(0));
    }
    let means: Vec<f64> = active
        .iter()
        .map(|&j| stats::mean(&x.iter().map(|r| r[j]).collect::<Vec<_>>()))
        .collect();
    let stds: Vec<f64> = active
        .iter()
        .zip(&means)
        .map(|(&j, &m)| {
            let v: f64 = (x.iter().map(|r| (r[j] - m).powi(2)).sum::<f64>() / n as f64).sqrt();
            if v > 0.0 {
                v
            } else {
                1.0
            }
        })
        .collect();
    let y_mean = stats::mean(y);
    let mut a = vec![vec![0.0; p]; p];
    let mut b = vec![0.0; p];
    for i in 0..n {
        let z: Vec<f64> = (0..p)
            .map(|k| (x[i][active[k]] - means[k]) / stds[k])
            .collect();
        let yc = y[i] - y_mean;
        for j in 0..p {
            b[j] += z[j] * yc;
            for k in 0..p {
                a[j][k] += z[j] * z[k];
            }
        }
    }
    for (j, row) in a.iter_mut().enumerate() {
        row[j] += lambda;
    }
    let w = solve(a, b)?;
    Ok((means, stds, y_mean, w))
}

/// 高斯消元（部分主元）。
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>, CalibrateError> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| {
                a[i][col]
                    .abs()
                    .partial_cmp(&a[j][col].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(col);
        if a[pivot][col].abs() < 1e-12 {
            return Err(CalibrateError::Singular(col));
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let d = a[col][col];
        for value in a[col].iter_mut().skip(col) {
            *value /= d;
        }
        b[col] /= d;

        let pivot_row = a[col].clone();
        let pivot_b = b[col];
        for (row, row_values) in a.iter_mut().enumerate() {
            if row == col {
                continue;
            }
            let f = row_values[col];
            if f == 0.0 {
                continue;
            }
            for (k, value) in row_values.iter_mut().enumerate().skip(col) {
                *value -= f * pivot_row[k];
            }
            b[row] -= f * pivot_b;
        }
    }
    Ok(b)
}

/// 用给定列、标准化参数与权重预测。
pub fn predict_with(
    active: &[usize],
    means: &[f64],
    stds: &[f64],
    intercept: f64,
    weights: &[f64],
    features: &FeatureVector,
) -> Result<f64, CalibrateError> {
    if active.len() != weights.len() || active.len() != means.len() || active.len() != stds.len() {
        return Err(CalibrateError::Dim {
            got: active.len(),
            want: weights.len(),
        });
    }
    let x = features.to_vec();
    let mut y = intercept;
    for (k, &j) in active.iter().enumerate() {
        y += weights[k] * (x[j] - means[k]) / stds[k];
    }
    Ok(y)
}

/// 用校准产物预测。
pub fn predict(
    cal: &crate::calibrate::Calibration,
    features: &FeatureVector,
) -> Result<f64, CalibrateError> {
    let active: Vec<usize> = cal
        .active_features
        .iter()
        .map(|name| {
            FEATURE_NAMES
                .iter()
                .position(|f| f == name)
                .ok_or(CalibrateError::Dim {
                    got: cal.active_features.len(),
                    want: FEATURE_NAMES.len(),
                })
        })
        .collect::<Result<_, _>>()?;
    let means: Vec<f64> = cal.standardization.iter().map(|s| s.mean).collect();
    let stds: Vec<f64> = cal.standardization.iter().map(|s| s.std).collect();
    predict_with(
        &active,
        &means,
        &stds,
        cal.intercept,
        &cal.weights,
        features,
    )
}
