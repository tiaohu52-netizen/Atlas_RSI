//! 耦合求解器用的小矩阵线性代数。
//!
//! 只处理求解器实际遇到的规模（`k_b,k_g ≤ 256`），因此用 Jacobi 旋转：
//! 不依赖外部 LAPACK、对近奇异矩阵稳定、结果可复算。

use std::cmp::Ordering;

/// 对称矩阵的 Jacobi 特征分解。
///
/// 输入 `a` 为 `n×n` 行主序；返回 `(特征值, 特征向量)`，特征值降序，
/// 特征向量按列存放：`v[i*n+j]` 是第 `j` 个特征向量的第 `i` 个分量。
pub fn sym_eigen(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    if n == 0 || a.len() != n * n {
        return Err(format!("sym_eigen 需要 n×n 矩阵，n={n}, len={}", a.len()));
    }
    if !a.iter().all(|v| v.is_finite()) {
        return Err("sym_eigen 输入含非有限值".to_string());
    }
    let mut m = a.to_vec();
    symmetrize(&mut m, n);
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let scale: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
    for _ in 0..200 {
        let mut off = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                off += m[p * n + q] * m[p * n + q];
            }
        }
        if off.sqrt() <= 1e-14 * scale {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq.abs() <= 1e-300 {
                    continue;
                }
                let app = m[p * n + p];
                let aqq = m[q * n + q];
                let theta = (aqq - app) / (2.0 * apq);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (1.0 + theta * theta).sqrt())
                } else {
                    -1.0 / (-theta + (1.0 + theta * theta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for k in 0..n {
                    let mkp = m[k * n + p];
                    let mkq = m[k * n + q];
                    m[k * n + p] = c * mkp - s * mkq;
                    m[k * n + q] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let mpk = m[p * n + k];
                    let mqk = m[q * n + k];
                    m[p * n + k] = c * mpk - s * mqk;
                    m[q * n + k] = s * mpk + c * mqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        m[j * n + j]
            .partial_cmp(&m[i * n + i])
            .unwrap_or(Ordering::Equal)
    });
    let eigvals: Vec<f64> = order.iter().map(|&i| m[i * n + i]).collect();
    let mut eigvecs = vec![0.0; n * n];
    for (new_j, &old_j) in order.iter().enumerate() {
        for i in 0..n {
            eigvecs[i * n + new_j] = v[i * n + old_j];
        }
    }
    Ok((eigvals, eigvecs))
}

/// 单边 Jacobi SVD；只返回降序奇异值（求解器不需要奇异向量）。
///
/// 数值内核唯一实现在 `atlas-nla-core::svd::singular_values`（R7 下沉）；这里保留
/// 耦合求解器的 `(usize, usize) -> Result<Vec<f64>, String>` 签名，错误转发具名原因
/// （含扫描预算内未收敛——旧实现静默交出 200 轮后的近似值，现在如实拒绝）。
pub fn singular_values(a: &[f64], rows: usize, cols: usize) -> Result<Vec<f64>, String> {
    let svd = atlas_nla_core::svd::singular_values(a, rows, cols).map_err(|e| e.to_string())?;
    Ok(svd.values)
}

/// 矩阵乘：`a` 是 `m×k`，`b` 是 `k×n`，返回 `m×n`。
pub fn matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            if av == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i * n + j] += av * b[p * n + j];
            }
        }
    }
    out
}

/// 矩阵乘向量：`a` 是 `m×n`。
pub fn matvec(a: &[f64], m: usize, n: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; m];
    for i in 0..m {
        let mut acc = 0.0;
        for j in 0..n {
            acc += a[i * n + j] * x[j];
        }
        out[i] = acc;
    }
    out
}

fn symmetrize(m: &mut [f64], n: usize) {
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (m[i * n + j] + m[j * n + i]);
            m[i * n + j] = avg;
            m[j * n + i] = avg;
        }
    }
}

#[cfg(test)]
mod tests;
