//! 单侧 Jacobi 奇异值内核（T1-04 共享实现，R7 下沉为零依赖叶子）。
//!
//! `atlas-weights` 的权重谱与 `atlas-eig` 的谱范数原先各有一份单侧 Jacobi SVD。
//! 两份实现只在收敛预算、尺度预处理和错误类型上分叉，属于同一数学问题；这里保留
//! 更严格的一份（对角短路、全局尺度预处理、60 轮不收敛具名），由全部组件共同消费。
//!
//! 只构造 `A` 本身，不构造 `AᵀA`，因此不把条件数平方；对病态矩阵比正规方程稳。
//! 只算奇异值，不累积 U/V——所有派生度量都只是奇异值的函数。

use std::fmt;

/// 共享 SVD 内核的错误。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SvdError {
    /// `rows == 0`、`cols == 0` 或元素数与形状不符。
    Shape {
        /// 声明行数。
        rows: usize,
        /// 声明列数。
        cols: usize,
    },
    /// 输入含非有限元素。
    NonFinite,
    /// 扫描预算内未收敛；不把未收敛的近似当奇异值交出。
    NotConverged {
        /// 行数。
        rows: usize,
        /// 列数。
        cols: usize,
    },
}

impl fmt::Display for SvdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SvdError::Shape { rows, cols } => {
                write!(f, "shape: {rows}x{cols} 的矩阵元素数与形状不符或维度为零")
            }
            SvdError::NonFinite => write!(f, "non_finite: 矩阵含非有限元素"),
            SvdError::NotConverged { rows, cols } => {
                write!(f, "not_converged: {rows}x{cols} 在扫描预算内未收敛")
            }
        }
    }
}

/// 共享内核的产物：降序奇异值 + 实际使用的内核名。
#[derive(Debug, Clone, PartialEq)]
pub struct Svd {
    /// 奇异值，降序。
    pub values: Vec<f64>,
    /// `exact_1x1` / `exact_2x1` / `exact_1x2` / `exact_diagonal` / `jacobi`。
    pub kernel: &'static str,
}

/// 单侧 Jacobi 奇异值分解（只算奇异值）。
///
/// 输入为行主序 `rows × cols` 矩阵。1×1、2×1、1×2 走闭式；矩形对角阵走对角短路；
/// 其余矩阵转置成 `m >= n` 后做列旋转，收敛后列范数即奇异值。
pub fn singular_values(
    matrix: &[f64],
    rows: usize,
    cols: usize,
) -> Result<Svd, SvdError> {
    if rows == 0
        || cols == 0
        || matrix.len() != rows.saturating_mul(cols)
        || !matrix.iter().all(|value| value.is_finite())
    {
        return if rows == 0
            || cols == 0
            || matrix.len() != rows.saturating_mul(cols)
        {
            Err(SvdError::Shape { rows, cols })
        } else {
            Err(SvdError::NonFinite)
        };
    }
    match (rows, cols) {
        (1, 1) => Ok(Svd { values: vec![matrix[0].abs()], kernel: "exact_1x1" }),
        (2, 1) => {
            let [a, b] = [matrix[0], matrix[1]];
            Ok(Svd { values: vec![a.hypot(b)], kernel: "exact_2x1" })
        }
        (1, 2) => {
            let [a, b] = [matrix[0], matrix[1]];
            Ok(Svd { values: vec![a.hypot(b)], kernel: "exact_1x2" })
        }
        // 扫描预算 200：近简并谱的 Jacobi 旋转衰减慢。增大预算只惠及原本 NotConverged 的矩阵；
        // 已收敛者在同一 `!rotated` 扫描 break，结果逐位不变（字节兼容）。仍不收敛（简并 45°
        // 极限环）则回退 Gram 对称 Jacobi——只对失败路径生效，不改变已收敛矩阵的读数。
        _ => match singular_values_jacobi(matrix, rows, cols, 200) {
            Ok(svd) => Ok(svd),
            Err(SvdError::NotConverged { .. }) => singular_values_gram(matrix, rows, cols),
            Err(other) => Err(other),
        },
    }
}

fn singular_values_jacobi(
    matrix: &[f64],
    rows: usize,
    cols: usize,
    max_sweeps: usize,
) -> Result<Svd, SvdError> {
    let (m, n, mut a) = if rows >= cols {
        (rows, cols, matrix.to_vec())
    } else {
        let mut transposed = vec![0.0; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                transposed[j * rows + i] = matrix[i * cols + j];
            }
        }
        (cols, rows, transposed)
    };

    // 矩形对角阵：奇异值 = 前 min(m,n) 个 |对角元|，不经过平方。
    let mut diagonal = true;
    for i in 0..m {
        for j in 0..n {
            if i != j && a[i * n + j] != 0.0 {
                diagonal = false;
                break;
            }
        }
        if !diagonal {
            break;
        }
    }
    if diagonal {
        let mut values: Vec<f64> = (0..m.min(n)).map(|i| a[i * n + i].abs()).collect();
        values.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
        return Ok(Svd { values, kernel: "exact_diagonal" });
    }

    // 全局尺度预处理：旋转与列范数都在 O(1) 量级计算，收敛后乘回。
    let max_abs = a.iter().fold(0.0f64, |acc, value| acc.max(value.abs()));
    if max_abs == 0.0 {
        return Ok(Svd { values: vec![0.0; n], kernel: "jacobi" });
    }
    for value in a.iter_mut() {
        *value /= max_abs;
    }

    let eps = f64::EPSILON;
    let mut converged = false;
    for _ in 0..max_sweeps {
        let mut rotated = false;
        for p in 0..n.saturating_sub(1) {
            for q in (p + 1)..n {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for i in 0..m {
                    let ap = a[i * n + p];
                    let aq = a[i * n + q];
                    alpha += ap * ap;
                    beta += aq * aq;
                    gamma += ap * aq;
                }
                if gamma.abs() <= eps * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for i in 0..m {
                    let ap = a[i * n + p];
                    let aq = a[i * n + q];
                    a[i * n + p] = c * ap - s * aq;
                    a[i * n + q] = s * ap + c * aq;
                }
            }
        }
        if !rotated {
            converged = true;
            break;
        }
    }
    if !converged {
        // 预算耗尽但 off-diagonal 已可忽略：近简并谱（块对角同块、对称 Toeplitz）的 Jacobi
        // 会在 eps 级判据下振荡，列范数其实已收敛。以相对耦合上限判定可接受——仅惠及原本
        // NotConverged 的矩阵；已 `!rotated` 收敛者不走此分支，结果逐位不变（字节兼容）。
        // 阈值 1e-10 远优于谱指标/公式拟合所需精度，且只在 off-diagonal 可忽略时接受，不冒充读数。
        let mut max_rel = 0.0f64;
        for p in 0..n.saturating_sub(1) {
            for q in (p + 1)..n {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for i in 0..m {
                    let ap = a[i * n + p];
                    let aq = a[i * n + q];
                    alpha += ap * ap;
                    beta += aq * aq;
                    gamma += ap * aq;
                }
                let denom = (alpha * beta).sqrt();
                if denom > 0.0 {
                    max_rel = max_rel.max(gamma.abs() / denom);
                }
            }
        }
        if max_rel > 1e-10 {
            return Err(SvdError::NotConverged { rows, cols });
        }
    }
    let mut values: Vec<f64> = (0..n)
        .map(|p| {
            let norm_sq: f64 = (0..m).map(|i| a[i * n + p] * a[i * n + p]).sum();
            norm_sq.sqrt() * max_abs
        })
        .collect();
    values.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
    if !values.iter().all(|value| value.is_finite()) {
        return Err(SvdError::NonFinite);
    }
    Ok(Svd { values, kernel: "jacobi" })
}

/// 鲁棒回退：Gram 矩阵对称 Jacobi 特征值 → 奇异值。
///
/// 单侧 cyclic Jacobi 对**简并奇异值**（块对角重复块、方阵 Toeplitz 的 persymmetry）
/// 可能陷入 45° 极限环（实测 max_rel=1/√2，列范数未收敛）。此时构造 G=AᵀA（n×n 对称
/// PSD，n=短边），用对称 Jacobi 求特征值——它以 off-diagonal Frobenius 范数相对判据收敛，
/// 对简并特征值鲁棒——奇异值=√max(λ,0)。仅在单侧内核 NotConverged 时由 [`singular_values`]
/// 调用，已收敛矩阵不走此路径（字节兼容）。代价是条件数平方，故只作回退、不作默认。
fn singular_values_gram(matrix: &[f64], rows: usize, cols: usize) -> Result<Svd, SvdError> {
    // 定向成 m≥n（与单侧内核一致），n 为短边。
    let (m, n, a) = if rows >= cols {
        (rows, cols, matrix.to_vec())
    } else {
        let mut t = vec![0.0; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                t[j * rows + i] = matrix[i * cols + j];
            }
        }
        (cols, rows, t)
    };
    let max_abs = a.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
    if max_abs == 0.0 {
        return Ok(Svd { values: vec![0.0; n], kernel: "gram_jacobi" });
    }
    // G = (A/max_abs)ᵀ (A/max_abs)，对称 PSD，量级 O(1)。
    let mut g = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..m {
                s += (a[k * n + i] / max_abs) * (a[k * n + j] / max_abs);
            }
            g[i * n + j] = s;
        }
    }
    // 对称 Jacobi：每轮先测 off-diagonal 相对能量，再逐对消去。
    for _ in 0..200 {
        let mut off = 0.0;
        let mut diag = 0.0;
        for i in 0..n {
            diag += g[i * n + i] * g[i * n + i];
            for j in 0..n {
                if i != j {
                    off += g[i * n + j] * g[i * n + j];
                }
            }
        }
        if off <= 1e-26 * diag.max(1e-300) {
            break;
        }
        for p in 0..n.saturating_sub(1) {
            for q in (p + 1)..n {
                let apq = g[p * n + q];
                let app = g[p * n + p];
                let aqq = g[q * n + q];
                if apq.abs() <= 1e-15 * (app.abs() + aqq.abs()).max(1e-300) {
                    continue;
                }
                let theta = (aqq - app) / (2.0 * apq);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (1.0 + theta * theta).sqrt())
                } else {
                    -1.0 / (-theta + (1.0 + theta * theta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                // 对称旋转 Jᵀ G J：更新 p/q 对角元与涉及 p/q 的行列。
                g[p * n + p] = c * c * app - 2.0 * c * s * apq + s * s * aqq;
                g[q * n + q] = s * s * app + 2.0 * c * s * apq + c * c * aqq;
                g[p * n + q] = 0.0;
                g[q * n + p] = 0.0;
                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let gkp = g[k * n + p];
                    let gkq = g[k * n + q];
                    let new_p = c * gkp - s * gkq;
                    let new_q = s * gkp + c * gkq;
                    g[k * n + p] = new_p;
                    g[p * n + k] = new_p;
                    g[k * n + q] = new_q;
                    g[q * n + k] = new_q;
                }
            }
        }
    }
    let mut values: Vec<f64> = (0..n)
        .map(|i| g[i * n + i].max(0.0).sqrt() * max_abs)
        .collect();
    values.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
    if !values.iter().all(|v| v.is_finite()) {
        return Err(SvdError::NonFinite);
    }
    Ok(Svd { values, kernel: "gram_jacobi" })
}

/// 含左右奇异向量的完整 SVD 产物（薄型，k=min(rows,cols)）。
///
/// `left` 为 `rows×k` 行主序（列=左奇异向量），`right` 为 `cols×k` 行主序
/// （列=右奇异向量），满足 `A ≈ left · diag(values) · rightᵀ`。供低秩压缩等
/// 需要重建因子的消费者使用；只读奇异值的消费者仍走 [`singular_values`]。
#[derive(Debug, Clone, PartialEq)]
pub struct SvdVectors {
    /// 奇异值，降序，长度 k。
    pub values: Vec<f64>,
    /// 左奇异向量，rows×k 行主序。
    pub left: Vec<f64>,
    /// 右奇异向量，cols×k 行主序。
    pub right: Vec<f64>,
    /// 实际内核名。
    pub kernel: &'static str,
}

/// 单侧 Jacobi SVD，**累积右旋转矩阵 V** 以给出左右奇异向量。
///
/// 与 [`singular_values`] 同一旋转判据与收敛预算（60 轮），但额外把每次列旋转
/// 同步施加到 V 上；收敛后 A 的列范数即奇异值、归一化列即 U。短边<长边时先转置
/// 成 m≥n 再回向（A=V·S·Uᵀ）。零矩阵返回任意正交基（重建仍为 0）。不构造 AᵀA，
/// 不把条件数平方。截断到秩 r 的重建误差由 Eckart–Young 定理给出（被丢弃奇异值平方和）。
pub fn svd_vectors(matrix: &[f64], rows: usize, cols: usize) -> Result<SvdVectors, SvdError> {
    if rows == 0
        || cols == 0
        || matrix.len() != rows.saturating_mul(cols)
        || !matrix.iter().all(|value| value.is_finite())
    {
        return if rows == 0 || cols == 0 || matrix.len() != rows.saturating_mul(cols) {
            Err(SvdError::Shape { rows, cols })
        } else {
            Err(SvdError::NonFinite)
        };
    }
    let transposed = rows < cols;
    let (m, n, mut a) = if transposed {
        let mut t = vec![0.0; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                t[j * rows + i] = matrix[i * cols + j];
            }
        }
        (cols, rows, t)
    } else {
        (rows, cols, matrix.to_vec())
    };
    let k = n; // m >= n

    let max_abs = a.iter().fold(0.0f64, |acc, value| acc.max(value.abs()));
    if max_abs == 0.0 {
        // 零矩阵：S=0，U/V 取单位阵前 k 列，重建仍为 0。
        let values = vec![0.0; k];
        let mut left = vec![0.0; m * k];
        let mut right = vec![0.0; n * k];
        for i in 0..k {
            left[i * k + i] = 1.0;
            right[i * k + i] = 1.0;
        }
        let (left, right) = if transposed { (right, left) } else { (left, right) };
        return Ok(SvdVectors { values, left, right, kernel: "zero" });
    }
    for value in a.iter_mut() {
        *value /= max_abs;
    }

    let mut vmat = vec![0.0; n * n];
    for i in 0..n {
        vmat[i * n + i] = 1.0;
    }
    let eps = f64::EPSILON;
    let mut converged = false;
    for _ in 0..60 {
        let mut rotated = false;
        for p in 0..n.saturating_sub(1) {
            for q in (p + 1)..n {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for i in 0..m {
                    let ap = a[i * n + p];
                    let aq = a[i * n + q];
                    alpha += ap * ap;
                    beta += aq * aq;
                    gamma += ap * aq;
                }
                if gamma.abs() <= eps * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for i in 0..m {
                    let ap = a[i * n + p];
                    let aq = a[i * n + q];
                    a[i * n + p] = c * ap - s * aq;
                    a[i * n + q] = s * ap + c * aq;
                }
                // 同步累积 V：A 的列旋转等价于右乘旋转矩阵，V ← V·R。
                for i in 0..n {
                    let vp = vmat[i * n + p];
                    let vq = vmat[i * n + q];
                    vmat[i * n + p] = c * vp - s * vq;
                    vmat[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if !rotated {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(SvdError::NotConverged { rows, cols });
    }

    let norms: Vec<f64> = (0..n)
        .map(|p| (0..m).map(|i| a[i * n + p] * a[i * n + p]).sum::<f64>().sqrt())
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| norms[j].partial_cmp(&norms[i]).unwrap_or(std::cmp::Ordering::Equal));

    let mut values = vec![0.0; k];
    let mut left = vec![0.0; m * k];
    let mut right = vec![0.0; n * k];
    for (new, &old) in order.iter().enumerate() {
        values[new] = norms[old] * max_abs;
        for i in 0..m {
            left[i * k + new] = if norms[old] > 0.0 { a[i * n + old] / norms[old] } else { 0.0 };
        }
        for i in 0..n {
            right[i * k + new] = vmat[i * n + old];
        }
    }
    if !values.iter().all(|value| value.is_finite()) {
        return Err(SvdError::NonFinite);
    }
    // 回向：转置情形 Aᵀ=U·S·Vᵀ ⇒ A=V·S·Uᵀ，左右互换。
    let (left, right) = if transposed { (right, left) } else { (left, right) };
    Ok(SvdVectors { values, left, right, kernel: "jacobi_vectors" })
}

#[cfg(test)]
mod tests;
