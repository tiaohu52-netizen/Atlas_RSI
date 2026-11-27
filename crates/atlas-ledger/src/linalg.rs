//! 小规模稠密线性代数（只服务三索引角色卡）。
//!
//! `R(z,f,v) = -g_f^T G_vv^{-1} g_z` 需要 `G_vv^{-1}` 与 `cond(G_vv)`。
//! 变量组的维度是「一组变量」而不是全参数，实际规模很小；这里用
//! 带部分主元的高斯-约旦求逆 + Jacobi 特征值求条件数，避免引入大型依赖，
//! 也避免把「奇异」当成 0 悄悄算过去。
//!
//! 约定：矩阵按行存储，必须方阵；所有输入先验有限性。

use crate::error::LedgerError;

/// 方阵校验：非空、行数一致、列数等于行数、元素有限。
pub fn check_square(matrix: &[Vec<f64>], what: &str) -> Result<usize, LedgerError> {
    let n = matrix.len();
    if n == 0 {
        return Err(LedgerError::Dimension(format!("{what} 为空")));
    }
    for (i, row) in matrix.iter().enumerate() {
        if row.len() != n {
            return Err(LedgerError::Dimension(format!(
                "{what} 第 {i} 行长度 {}，应为 {n}",
                row.len()
            )));
        }
        for (j, value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(LedgerError::NonFinite(format!("{what}[{i}][{j}]")));
            }
        }
    }
    Ok(n)
}

/// 要求两个向量等长且有限。
pub fn check_vec_pair(a: &[f64], b: &[f64], what: &str) -> Result<usize, LedgerError> {
    if a.len() != b.len() {
        return Err(LedgerError::Dimension(format!(
            "{what} 长度 {} vs {}",
            a.len(),
            b.len()
        )));
    }
    if a.is_empty() {
        return Err(LedgerError::Dimension(format!("{what} 为空")));
    }
    for (i, value) in a.iter().enumerate() {
        if !value.is_finite() {
            return Err(LedgerError::NonFinite(format!("{what}.a[{i}]")));
        }
    }
    for (i, value) in b.iter().enumerate() {
        if !value.is_finite() {
            return Err(LedgerError::NonFinite(format!("{what}.b[{i}]")));
        }
    }
    Ok(a.len())
}

/// 点积；调用方先做长度校验。
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// 矩阵乘向量。
pub fn mat_vec(matrix: &[Vec<f64>], vector: &[f64]) -> Result<Vec<f64>, LedgerError> {
    let n = check_square(matrix, "matrix")?;
    if vector.len() != n {
        return Err(LedgerError::Dimension(format!(
            "mat_vec：向量长度 {}，矩阵维度 {n}",
            vector.len()
        )));
    }
    let mut out = vec![0.0; n];
    for (i, row) in matrix.iter().enumerate() {
        let mut sum = 0.0;
        for (j, value) in row.iter().enumerate() {
            sum += value * vector[j];
        }
        out[i] = sum;
    }
    Ok(out)
}

/// 高斯-约旦求逆（部分主元）。
///
/// 奇异矩阵返回 [`LedgerError::Linear`]；不自动加 ridge，因为 ridge 会改变
/// `G_vv` 的语义，必须由调用方显式声明。
pub fn invert(matrix: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, LedgerError> {
    let n = check_square(matrix, "G")?;
    let mut a = matrix.to_vec();
    let mut inv = vec![vec![0.0; n]; n];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| {
                a[i][col]
                    .abs()
                    .partial_cmp(&a[j][col].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .ok_or_else(|| LedgerError::Linear("求逆时找不到主元".to_string()))?;
        if a[pivot][col].abs() < 1e-14 {
            return Err(LedgerError::Linear(format!(
                "G 在列 {col} 上奇异（主元 {:.3e}）",
                a[pivot][col]
            )));
        }
        if pivot != col {
            a.swap(pivot, col);
            inv.swap(pivot, col);
        }
        let scale = a[col][col];
        for j in 0..n {
            a[col][j] /= scale;
            inv[col][j] /= scale;
        }
        for i in 0..n {
            if i == col {
                continue;
            }
            let factor = a[i][col];
            if factor == 0.0 {
                continue;
            }
            for j in 0..n {
                a[i][j] -= factor * a[col][j];
                inv[i][j] -= factor * inv[col][j];
            }
        }
    }
    Ok(inv)
}

/// 对称矩阵的 Jacobi 特征值（升序）。
///
/// 只用于条件数；非对称输入返回错误，避免把非对称矩阵的条件数当真的用。
#[allow(clippy::needless_range_loop)]
pub fn symmetric_eigenvalues(matrix: &[Vec<f64>]) -> Result<Vec<f64>, LedgerError> {
    let n = check_square(matrix, "G")?;
    for i in 0..n {
        for j in 0..i {
            let scale = matrix[i][j].abs().max(matrix[j][i].abs()).max(1.0);
            if (matrix[i][j] - matrix[j][i]).abs() > 1e-10 * scale {
                return Err(LedgerError::Linear(format!(
                    "G 不是对称矩阵：G[{i}][{j}]={}，G[{j}][{i}]={}",
                    matrix[i][j], matrix[j][i]
                )));
            }
        }
    }
    let mut a = matrix.to_vec();
    let max_sweeps = 50 * n.max(1);
    for _ in 0..max_sweeps {
        let mut off = 0.0;
        for i in 0..n {
            for j in 0..i {
                off += a[i][j] * a[i][j];
            }
        }
        if off <= 1e-24 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                if a[p][q].abs() <= 1e-18 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (1.0 + theta * theta).sqrt())
                } else {
                    -1.0 / (-theta + (1.0 + theta * theta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let app = a[p][p];
                let aqq = a[q][q];
                let apq = a[p][q];
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for k in 0..n {
                    if k != p && k != q {
                        let akp = a[k][p];
                        let akq = a[k][q];
                        a[k][p] = c * akp - s * akq;
                        a[p][k] = a[k][p];
                        a[k][q] = s * akp + c * akq;
                        a[q][k] = a[k][q];
                    }
                }
            }
        }
    }
    let mut values: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Ok(values)
}

/// 对称正定矩阵的 2-范数条件数；最小值 ≤ 0 返回 `inf`（奇异/不定）。
pub fn condition_number(matrix: &[Vec<f64>]) -> Result<f64, LedgerError> {
    let values = symmetric_eigenvalues(matrix)?;
    let max = values
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .abs();
    let min = values.iter().copied().fold(f64::INFINITY, f64::min).abs();
    if min <= 0.0 {
        return Ok(f64::INFINITY);
    }
    Ok(max / min)
}

#[cfg(test)]
mod tests;
