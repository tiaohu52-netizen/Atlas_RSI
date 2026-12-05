//! 实对称矩阵特征值的圆法 Jacobi 内核（升序谱）。

use super::super::*;

/// 圆法 Jacobi 求实对称矩阵的特征值：`row_major` 是 n×n 行主序元素，返回**升序**谱。
///
/// 为什么自己写而不引线代库：唯一入口与依赖表由 PROTOCOL 钉住（不引第二套 BLAS），
/// 而且这里只要特征值（不要特征向量），一屏就能写完并逐位核对。
///
/// 旋转取 (p,q) 平面内把 `a[p][q]` 消成 0 的那个角：
/// `θ = 0.5 · atan2(2 a_pq, a_qq − a_pp)`（于是 `|θ| ≤ π/4`，这是圆法收敛的标准取角），
/// 其余行列按 `Jᵀ A J` **显式**写出（不用累积式技巧：写错一个符号不会报错，
/// 只会静默交出错的谱 —— 这份实现与 `numpy.linalg.eigvalsh` 逐位对到 1e-13，
/// 见 `atlas_runtime/tests/test_spectral_kernel_oracle.py`）。
/// 120 轮上限是数值口径：不收敛就点名报错，不把未收敛的近似当特征值交出。
pub(super) fn jacobi_eigenvalues(row_major: &[f64], n: usize) -> Result<Vec<f64>, FormulaError> {
    let mut a = row_major.to_vec();
    let scale = a.iter().fold(0.0f64, |acc, item| acc.max(item.abs()));
    if scale == 0.0 {
        return Ok(vec![0.0; n]);
    }
    let stop = scale * 1e-12;
    let ignore = scale * 1e-17;
    let mut converged = false;
    for _sweep in 0..120usize {
        let mut off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off <= stop * stop {
            converged = true;
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let pivot = a[p * n + q];
                if pivot.abs() <= ignore {
                    continue;
                }
                let angle = 0.5 * (2.0 * pivot).atan2(a[q * n + q] - a[p * n + p]);
                let (cos, sin) = (angle.cos(), angle.sin());
                let (pp, qq) = (a[p * n + p], a[q * n + q]);
                a[p * n + p] = cos * cos * pp - 2.0 * sin * cos * pivot + sin * sin * qq;
                a[q * n + q] = sin * sin * pp + 2.0 * sin * cos * pivot + cos * cos * qq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let (kp, kq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = cos * kp - sin * kq;
                    a[p * n + k] = a[k * n + p];
                    a[k * n + q] = sin * kp + cos * kq;
                    a[q * n + k] = a[k * n + q];
                }
            }
        }
    }
    if !converged {
        return Err(FormulaError::new(
            "value",
            usize::MAX,
            format!("eigvalsh 在 120 轮 Jacobi 内没有收敛（{n}×{n}）；不把未收敛的近似当特征值交出"),
        ));
    }
    let mut eigen: Vec<f64> = (0..n).map(|index| a[index * n + index]).collect();
    eigen.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    for item in &eigen {
        if !item.is_finite() {
            return Err(FormulaError::new(
                "value",
                usize::MAX,
                format!("eigvalsh 得到非有限特征值 {item}；这样的谱没有定义"),
            ));
        }
    }
    Ok(eigen)
}
