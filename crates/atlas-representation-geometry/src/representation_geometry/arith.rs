//! 纯算术原语：矩阵 helper、线性 CKA、TwoNN、相对表征、ridge readout 与 R²。

// ---------------------------------------------------------------------------
// 矩阵 helper（行=样本，列=特征）；纯算术，无依赖
// ---------------------------------------------------------------------------

/// 校验矩阵非空、各行等长、全部有限，返回 `(行数, 列数)`。
fn matrix_shape(matrix: &[Vec<f64>]) -> Option<(usize, usize)> {
    if matrix.is_empty() {
        return None;
    }
    let cols = matrix[0].len();
    if cols == 0 {
        return None;
    }
    if matrix.iter().any(|row| row.len() != cols) {
        return None;
    }
    if matrix.iter().flatten().any(|value| !value.is_finite()) {
        return None;
    }
    Some((matrix.len(), cols))
}

/// 按列中心化。
fn center(matrix: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let (rows, cols) = matrix_shape(matrix)?;
    let means: Vec<f64> = (0..cols)
        .map(|j| matrix.iter().map(|row| row[j]).sum::<f64>() / rows as f64)
        .collect();
    Some(
        matrix
            .iter()
            .map(|row| (0..cols).map(|j| row[j] - means[j]).collect())
            .collect(),
    )
}

/// `a^T b` 的平坦 `(a_cols x b_cols)` 矩阵；行共享。
fn cross(a: &[Vec<f64>], b: &[Vec<f64>]) -> Option<Vec<f64>> {
    let (rows, a_cols) = matrix_shape(a)?;
    let (b_rows, b_cols) = matrix_shape(b)?;
    if rows != b_rows {
        return None;
    }
    let mut out = vec![0.0; a_cols * b_cols];
    for i in 0..rows {
        for p in 0..a_cols {
            for q in 0..b_cols {
                out[p * b_cols + q] += a[i][p] * b[i][q];
            }
        }
    }
    Some(out)
}

fn frob_sq(matrix: &[f64]) -> f64 {
    matrix.iter().map(|value| value * value).sum()
}

// ---------------------------------------------------------------------------
// 线性 CKA（Kornblith 2019）—— building-block 边复用，不重拥有
// ---------------------------------------------------------------------------

/// 线性 CKA：`||Xc^T Yc||_F^2 / (||Xc^T Xc||_F ||Yc^T Yc||_F)`。
///
/// **复用为边**：与 J8 `representation.compare` / Kornblith 2019 同量；X6 不重拥有
/// CKA 的语义与白名单。行数不一致、零方差或非有限输入返回 `None`。
pub fn linear_cka(x: &[Vec<f64>], y: &[Vec<f64>]) -> Option<f64> {
    let (x_rows, _x_cols) = matrix_shape(x)?;
    let (y_rows, _y_cols) = matrix_shape(y)?;
    if x_rows != y_rows {
        return None;
    }
    let xc = center(x)?;
    let yc = center(y)?;
    let num = frob_sq(&cross(&xc, &yc)?);
    let den = (frob_sq(&cross(&xc, &xc)?) * frob_sq(&cross(&yc, &yc)?)).sqrt();
    if den == 0.0 || !den.is_finite() || !num.is_finite() {
        return None;
    }
    Some((num / den).clamp(0.0, 1.0))
}

/// 逐对 CKA；不可定义的对跳过（不补 0）。
pub(super) fn pairwise_cka_values(mats: &[Vec<Vec<f64>>]) -> Vec<f64> {
    let mut values = Vec::new();
    for i in 0..mats.len() {
        for j in (i + 1)..mats.len() {
            if let Some(value) = linear_cka(&mats[i], &mats[j]) {
                values.push(value);
            }
        }
    }
    values
}

/// 种群平均成对 CKA（Huh 2024 的种群聚合语义；CKA 复用为边）。
pub fn mean_pairwise_cka(mats: &[Vec<Vec<f64>>]) -> Option<f64> {
    let values = pairwise_cka_values(mats);
    if values.is_empty() {
        None
    } else {
        Some(values.iter().sum::<f64>() / values.len() as f64)
    }
}

// ---------------------------------------------------------------------------
// E1：内禀维数 TwoNN（Facco et al. 2017）
// ---------------------------------------------------------------------------

/// 计算每点的 `mu = r2 / r1`，过滤 `mu > 1` 且有限，升序返回。
pub(super) fn twonn_mu(points: &[Vec<f64>]) -> Option<Vec<f64>> {
    let (n, p) = matrix_shape(points)?;
    if n < 3 {
        return None;
    }
    let mut mu = Vec::with_capacity(n);
    for i in 0..n {
        let mut distances: Vec<f64> = (0..n)
            .map(|j| {
                (0..p)
                    .map(|k| {
                        let delta = points[i][k] - points[j][k];
                        delta * delta
                    })
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        distances[i] = f64::INFINITY;
        distances.sort_by(|a, b| a.partial_cmp(b).expect("finite distances"));
        if distances[0] > 0.0 && distances[1].is_finite() {
            mu.push(distances[1] / distances[0]);
        }
    }
    mu.retain(|&value| value > 1.0 && value.is_finite());
    mu.sort_by(|a, b| a.partial_cmp(b).expect("finite mu"));
    Some(mu)
}

/// 过原点最小二乘斜率 `d = sum(x*y)/sum(x*x)`。
pub fn twonn_slope(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() != y.len() || x.len() < 2 {
        return None;
    }
    if x.iter().chain(y).any(|value| !value.is_finite()) {
        return None;
    }
    let xx: f64 = x.iter().map(|value| value * value).sum();
    if xx == 0.0 || !xx.is_finite() {
        return None;
    }
    let xy: f64 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
    if !xy.is_finite() {
        return None;
    }
    Some(xy / xx)
}

/// TwoNN MLE 交叉校验：`log(mu) ~ Exp(d) => d = N / sum(log mu)`。
pub fn twonn_mle(mu: &[f64]) -> Option<f64> {
    if mu.is_empty() {
        return None;
    }
    if mu.iter().any(|value| !value.is_finite() || *value <= 0.0) {
        return None;
    }
    let sum: f64 = mu.iter().map(|value| value.ln()).sum();
    if sum == 0.0 || !sum.is_finite() {
        return None;
    }
    Some(mu.len() as f64 / sum)
}

/// 由 `mu` 拟合 TwoNN 斜率：丢弃顶部 `discard` 比例后过原点最小二乘。
pub(super) fn twonn_fit(mu: &[f64], discard: f64) -> Option<f64> {
    if !discard.is_finite() || discard <= 0.0 || discard >= 1.0 {
        return None;
    }
    let big_n = mu.len();
    if big_n < 3 {
        return None;
    }
    let keep = ((big_n as f64 * (1.0 - discard)) as usize).max(3).min(big_n);
    let mut xs = Vec::with_capacity(keep);
    let mut ys = Vec::with_capacity(keep);
    for i in 0..keep {
        let f = (i + 1) as f64 / big_n as f64;
        xs.push(mu[i].ln());
        ys.push(-(1.0 - f).ln());
    }
    twonn_slope(&xs, &ys)
}

/// 完整 TwoNN 管线（暴力 `O(n^2 p)`，仅适用于小集合）。
pub fn twonn_id(points: &[Vec<f64>], discard: f64) -> Option<f64> {
    let mu = twonn_mu(points)?;
    twonn_fit(&mu, discard)
}

// ---------------------------------------------------------------------------
// E3：相对表征 + 零样本缝合（Moschella et al. 2023）
// ---------------------------------------------------------------------------

/// 相对表征：每行到各固定 anchor 的余弦相似度向量；对等距变换不变。
pub fn relative_rep(a: &[Vec<f64>], anchor_idx: &[usize]) -> Option<Vec<Vec<f64>>> {
    let (rows, _cols) = matrix_shape(a)?;
    if anchor_idx.is_empty() {
        return None;
    }
    if anchor_idx.iter().any(|&index| index >= rows) {
        return None;
    }
    let normalize = |row: &[f64]| -> Vec<f64> {
        let norm = row.iter().map(|value| value * value).sum::<f64>().sqrt().max(1e-12);
        row.iter().map(|value| value / norm).collect()
    };
    let normalized: Vec<Vec<f64>> = a.iter().map(|row| normalize(row)).collect();
    let anchors: Vec<Vec<f64>> = anchor_idx.iter().map(|&index| normalize(&a[index])).collect();
    Some(
        normalized
            .iter()
            .map(|row| {
                anchors
                    .iter()
                    .map(|anchor| {
                        row.iter()
                            .zip(anchor.iter())
                            .map(|(u, v)| u * v)
                            .sum()
                    })
                    .collect()
            })
            .collect(),
    )
}

/// 高斯消元（部分主元）解 `A w = b`；秩亏返回 `None`。
fn solve(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    if n == 0 || a.len() != n {
        return None;
    }
    if a.iter().any(|row| row.len() != n) {
        return None;
    }
    if a.iter().flatten().chain(b).any(|value| !value.is_finite()) {
        return None;
    }
    let mut m: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut row = a[i].clone();
            row.push(b[i]);
            row
        })
        .collect();
    for c in 0..n {
        let pivot = (c..n)
            .max_by(|&i, &j| m[i][c].abs().partial_cmp(&m[j][c].abs()).expect("finite pivot"))?;
        if m[pivot][c].abs() < 1e-14 {
            return None;
        }
        m.swap(c, pivot);
        for i in (c + 1)..n {
            let factor = m[i][c] / m[c][c];
            for k in c..=n {
                m[i][k] -= factor * m[c][k];
            }
        }
    }
    let mut w = vec![0.0; n];
    for i in (0..n).rev() {
        let sum: f64 = m[i][i + 1..n]
            .iter()
            .zip(w[i + 1..n].iter())
            .map(|(a, b)| a * b)
            .sum();
        w[i] = (m[i][n] - sum) / m[i][i];
    }
    Some(w)
}

/// ridge readout：在 `(r_tr, t_tr)` 上拟合，**不重训**直接预测 `r_te`。
pub fn ridge_fit_predict(
    r_tr: &[Vec<f64>],
    t_tr: &[f64],
    r_te: &[Vec<f64>],
    lam: f64,
) -> Option<Vec<f64>> {
    let (n_tr, d) = matrix_shape(r_tr)?;
    if d == 0 || t_tr.len() != n_tr {
        return None;
    }
    if t_tr.iter().any(|value| !value.is_finite()) {
        return None;
    }
    if !lam.is_finite() || lam < 0.0 {
        return None;
    }
    if r_te.is_empty() {
        return Some(Vec::new());
    }
    let (_n_te, d_te) = matrix_shape(r_te)?;
    if d_te != d {
        return None;
    }
    let rt = |j: usize, k: usize| -> f64 { r_tr.iter().map(|row| row[j] * row[k]).sum() };
    let a: Vec<Vec<f64>> = (0..d)
        .map(|j| {
            (0..d)
                .map(|k| rt(j, k) + if j == k { lam } else { 0.0 })
                .collect()
        })
        .collect();
    let b: Vec<f64> = (0..d)
        .map(|j| r_tr.iter().zip(t_tr).map(|(row, &t)| row[j] * t).sum())
        .collect();
    let w = solve(&a, &b)?;
    Some(
        r_te.iter()
            .map(|row| row.iter().zip(&w).map(|(u, v)| u * v).sum())
            .collect(),
    )
}

/// 决定系数 `R^2 = 1 - SS_res/SS_tot`；`SS_tot = 0` 时返回 `None`（不补 0）。
pub fn r2_score(t: &[f64], pred: &[f64]) -> Option<f64> {
    if t.len() != pred.len() || t.is_empty() {
        return None;
    }
    if t.iter().chain(pred).any(|value| !value.is_finite()) {
        return None;
    }
    let mean = t.iter().sum::<f64>() / t.len() as f64;
    let ss_tot: f64 = t.iter().map(|value| (value - mean) * (value - mean)).sum();
    if ss_tot == 0.0 || !ss_tot.is_finite() {
        return None;
    }
    let ss_res: f64 = t
        .iter()
        .zip(pred)
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    if !ss_res.is_finite() {
        return None;
    }
    Some(1.0 - ss_res / ss_tot)
}

pub(super) fn sample_std(values: &[f64]) -> Option<f64> {
    if values.len() < 2 {
        return None;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / (values.len() - 1) as f64;
    if !variance.is_finite() || variance < 0.0 {
        return None;
    }
    Some(variance.sqrt())
}
