/// Marchenko–Pastur 特征值 CDF（标准 σ²=1，形状比 γ=rows/cols∈(0,1]）。
///
/// MP 密度 `f(λ)=√((b−λ)(λ−a))/(2πγλ)`，支撑 `[a,b]=[(1∓√γ)²]`。
/// 用代换 `λ=a+(b−a)sin²θ` 去掉两端平方根奇点后复合 Simpson 积分，
/// 被积函数光滑，256 段即可到 ~1e-9。γ=1 时 a=0，θ=0 处用极限值避免 0/0。
fn mp_eigenvalue_cdf(x: f64, gamma: f64) -> f64 {
    let sqrt_g = gamma.sqrt();
    let a = (1.0 - sqrt_g).powi(2);
    let b = (1.0 + sqrt_g).powi(2);
    if x <= a {
        return 0.0;
    }
    if x >= b {
        return 1.0;
    }
    let span = b - a;
    let theta_x = ((x - a) / span).sqrt().asin();
    let integrand = |theta: f64| {
        let s2 = theta.sin().powi(2);
        let c2 = theta.cos().powi(2);
        let denom = a + span * s2;
        if denom <= 0.0 {
            span / (std::f64::consts::PI * gamma)
        } else {
            span * span * s2 * c2 / (std::f64::consts::PI * gamma * denom)
        }
    };
    let panels = 256usize;
    let h = theta_x / panels as f64;
    let mut sum = integrand(0.0) + integrand(theta_x);
    for i in 1..panels {
        let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += weight * integrand(i as f64 * h);
    }
    (sum * h / 3.0).clamp(0.0, 1.0)
}

/// 经验谱对 MP 律的 Kolmogorov–Smirnov 偏离。
///
/// 口径：特征值 `λ=s²` 先按均值归一（MP 标准律均值=1），使指标对整体尺度不变，
/// 度量的是谱形状偏离 iid MP 参照的程度。对 `iid_gaussian`（entries~N(0,1/cols)）
/// 这是拟合优度：随短边增大 KS→0（谱收敛到 MP）；对含植入结构的族则是「偏离 iid
/// 参照」的读数，不声称该族本身服从 MP。空谱/零能量返回 None，不补 0。
pub(super) fn mp_ks_deviation(singular_values: &[f64], rows: usize, cols: usize) -> Option<f64> {
    if rows == 0 || cols == 0 || singular_values.is_empty() {
        return None;
    }
    let gamma = rows as f64 / cols as f64;
    if !(gamma > 0.0 && gamma <= 1.0) {
        return None;
    }
    let mut lambda: Vec<f64> = singular_values.iter().map(|s| s * s).collect();
    let mean = lambda.iter().sum::<f64>() / lambda.len() as f64;
    if !(mean > 0.0) || !mean.is_finite() {
        return None;
    }
    for value in &mut lambda {
        *value /= mean;
    }
    lambda.sort_by(|left, right| left.total_cmp(right));
    let n = lambda.len() as f64;
    let mut ks = 0.0f64;
    for (index, &x) in lambda.iter().enumerate() {
        let cdf = mp_eigenvalue_cdf(x, gamma);
        let d_plus = (index + 1) as f64 / n - cdf;
        let d_minus = cdf - index as f64 / n;
        ks = ks.max(d_plus).max(d_minus);
    }
    ks.is_finite().then_some(ks)
}
