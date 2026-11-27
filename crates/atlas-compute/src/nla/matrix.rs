//! Explicit matrix objects and arithmetic for the KA0 certificates.

use atlas_nla_core::svd::singular_values;

use super::NlaError;

// ---------------------------------------------------------------------------
// KA0 显式矩阵算术（纯数学对象，零模型）。
// 这些是 ρ / SPD / κ 在**显式给定矩阵**上的 L1 生产者。
// ---------------------------------------------------------------------------

/// 稠密行主序矩阵（KA0 对象）。
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    /// 阶数。
    pub n: usize,
    /// 行主序元素。
    pub data: Vec<f64>,
}

impl Matrix {
    /// 读元素。
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.n + j]
    }
    /// 写元素。
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.n + j] = v;
    }
}

/// Wilkinson 矩阵 `W_n`：单位对角、下次对角线全 −1、末列全 1。
/// GEPP growth factor 在此达到最坏 `2^{n−1}`（Wilkinson 1961）。
pub fn wilkinson_matrix(n: usize) -> Matrix {
    let mut a = Matrix { n, data: vec![0.0; n * n] };
    for i in 0..n {
        for j in 0..n {
            let v = if j == n - 1 {
                1.0
            } else if i == j {
                1.0
            } else if i > j {
                -1.0
            } else {
                0.0
            };
            a.set(i, j, v);
        }
    }
    a
}

/// 最坏 GEPP growth factor 闭式 `2^{n−1}`（定理值，`n−1 ≤ 52` 时 f64 精确）。
/// L2 派生量，绝不与实测 ρ 混填同一槽。
pub fn wilkinson_growth_closed_form(n: u32) -> f64 {
    2.0f64.powi(n as i32 - 1)
}

/// 1D Laplacian `tridiag(−1, 2, −1)`：SPD，谱闭式。
pub fn laplacian_1d(n: usize) -> Matrix {
    let mut a = Matrix { n, data: vec![0.0; n * n] };
    for i in 0..n {
        a.set(i, i, 2.0);
        if i > 0 {
            a.set(i, i - 1, -1.0);
            a.set(i - 1, i, -1.0);
        }
    }
    a
}

/// 闭式特征值 `λ_k = 4 sin²(kπ/(2(n+1)))`，`k = 1..n`。
pub fn laplacian_eig_closed_form(k: u32, n: u32) -> f64 {
    let t = std::f64::consts::PI * k as f64 / (2.0 * (n as f64 + 1.0));
    4.0 * t.sin() * t.sin()
}

/// 闭式 `κ₂(T_n) = cot²(π/(2(n+1)))`。
pub fn laplacian_kappa_closed_form(n: u32) -> f64 {
    laplacian_eig_closed_form(n, n) / laplacian_eig_closed_form(1, n)
}

/// Hilbert 矩阵 `H_ij = 1/(i+j+1)`：经典病态参照（`H₁₃` 的 `κ₂ ~ 10¹⁸ > 1/u_f64`）。
pub fn hilbert_matrix(n: usize) -> Matrix {
    let mut a = Matrix { n, data: vec![0.0; n * n] };
    for i in 0..n {
        for j in 0..n {
            a.set(i, j, 1.0 / (i + j + 1) as f64);
        }
    }
    a
}

/// 行对角占优谓词（显式矩阵实测，KA0）。
pub fn is_row_diag_dominant(a: &Matrix) -> bool {
    for i in 0..a.n {
        let mut off = 0.0;
        for j in 0..a.n {
            if j != i {
                off += a.at(i, j).abs();
            }
        }
        if a.at(i, i).abs() < off {
            return false;
        }
    }
    true
}

/// 显式矩阵上的 GEPP 实测 growth factor `ρ = max|U| / max|A|`。
/// 零矩阵 / 零主元 ⇒ `undetermined`，不兜底。
pub fn gepp_growth(a: &Matrix) -> Result<f64, NlaError> {
    let n = a.n;
    let mut u = a.clone();
    let mut max_a = 0.0f64;
    for &v in &a.data {
        max_a = max_a.max(v.abs());
    }
    if max_a == 0.0 {
        return Err(NlaError::undetermined(
            "growth_undefined: 零矩阵 ⇒ ρ 无定义",
        ));
    }
    let mut max_seen = max_a;
    for k in 0..n {
        let mut piv = k;
        let mut best = u.at(k, k).abs();
        for i in (k + 1)..n {
            let v = u.at(i, k).abs();
            if v > best {
                best = v;
                piv = i;
            }
        }
        if best == 0.0 {
            return Err(NlaError::undetermined(format!(
                "singular: 第 {k} 列出现零主元"
            )));
        }
        if piv != k {
            for j in 0..n {
                let t = u.at(k, j);
                u.set(k, j, u.at(piv, j));
                u.set(piv, j, t);
            }
        }
        for i in (k + 1)..n {
            let f = u.at(i, k) / u.at(k, k);
            u.set(i, k, 0.0);
            for j in (k + 1)..n {
                let v = u.at(i, j) - f * u.at(k, j);
                u.set(i, j, v);
                max_seen = max_seen.max(v.abs());
            }
        }
    }
    Ok(max_seen / max_a)
}

/// 显式矩阵的 Cholesky 上因子 `R`（`A = RᵀR`）。
/// 非正主元 ⇒ `undetermined` 并给出失败步（非 SPD 或极端病态的可观测征兆）；绝不修复。
pub fn cholesky_upper(a: &Matrix) -> Result<Matrix, NlaError> {
    let n = a.n;
    let mut r = Matrix { n, data: vec![0.0; n * n] };
    for j in 0..n {
        for i in 0..j {
            let mut s = a.at(i, j);
            for k in 0..i {
                s -= r.at(k, i) * r.at(k, j);
            }
            r.set(i, j, s / r.at(i, i));
        }
        let mut s = a.at(j, j);
        for k in 0..j {
            s -= r.at(k, j) * r.at(k, j);
        }
        if s <= 0.0 {
            return Err(NlaError::undetermined(format!(
                "cholesky_breakdown: 第 {j} 步出现非正主元 {s}"
            )));
        }
        r.set(j, j, s.sqrt());
    }
    Ok(r)
}

/// `κ₂(A) = σ_max/σ_min`：对**A 本身**做单侧 Jacobi SVD（KA0 显式矩阵）。
///
/// 刻意不对 `AᵀA` 做特征分解：平方会把条件数平方，`σ_min²` 低于矩阵元的
/// 舍入地板（H₁₃ 的 `σ_min ~ 10⁻¹⁸` ⇒ `σ_min² ~ 10⁻³⁶` 在 f64 里被噪声淹没）。
/// 单侧 Jacobi 直接对小奇异值保持相对精度。奇异（`σ_min ≤ 0`）⇒ `undetermined`。
///
/// 数值内核唯一实现在 `atlas-nla-core::svd::singular_values`（T1-04 共享、R7 下沉）；
/// 本函数只做 κ₂ 读数组装。扫描预算内未收敛时按具名错误交 `undetermined`，
/// 不把未收敛的近似当奇异值组装条件数。
pub fn condition_number_2(a: &Matrix) -> Result<f64, NlaError> {
    let n = a.n;
    if n == 0 {
        return Err(NlaError::undetermined("n_zero: 空矩阵"));
    }
    let svd = singular_values(&a.data, n, n).map_err(|error| {
        NlaError::undetermined(error.to_string())
    })?;
    let (Some(&sigma_max), Some(&sigma_min)) = (svd.values.first(), svd.values.last()) else {
        return Err(NlaError::undetermined("empty_svd: SVD 奇异值序列为空"));
    };
    if sigma_min <= 0.0 {
        return Err(NlaError::undetermined(format!(
            "singular: σ_min = {sigma_min} ≤ 0 ⇒ κ₂ 无定义"
        )));
    }
    Ok(sigma_max / sigma_min)
}

