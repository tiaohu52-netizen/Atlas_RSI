//! ALiBi 截断几何（斜率 / 熵 / 质量 / 半质量距离 / 饱和长度 / TV）与均匀零模型参照。

use crate::ExtrapError;

use super::eval_scalar;

/// ALiBi 斜率梯 `m_h = 2^{−8h/n}`，`h = 1..n`。
pub fn alibi_slopes(n_heads: u32) -> Result<Vec<f64>, ExtrapError> {
    if n_heads == 0 {
        return Err(ExtrapError::undetermined("n_heads_zero: 头数必须 ≥ 1"));
    }
    Ok((1..=n_heads)
        .map(|h| 2.0f64.powf(-8.0 * h as f64 / n_heads as f64))
        .collect())
}

/// 截断几何分布的 `r = e^{−m}`。
fn geo_r(m: f64) -> Result<f64, ExtrapError> {
    if !(m > 0.0 && m.is_finite()) {
        return Err(ExtrapError::undetermined(format!(
            "m_invalid: m={m} 必须为正有限"
        )));
    }
    Ok((-m).exp())
}

/// `r^k`，用 `exp(−m·k)` 防止下溢路径上的精度损失。
fn geo_pow(r: f64, m: f64, k: f64) -> f64 {
    let _ = r;
    (-m * k).exp()
}

/// 截断几何均值距离 `E[Δ] = [r − (i+1)r^{i+1} + i·r^{i+2}]/[(1−r)(1−r^{i+1})]`。
pub fn truncated_geometric_mean(m: f64, i: f64) -> Result<f64, ExtrapError> {
    let r = geo_r(m)?;
    if i < 0.0 {
        return Err(ExtrapError::undetermined("i_negative: 末位置 i ≥ 0"));
    }
    let ri1 = geo_pow(r, m, i + 1.0);
    let ri2 = geo_pow(r, m, i + 2.0);
    let numerator = r - (i + 1.0) * ri1 + i * ri2;
    let denominator = (1.0 - r) * (1.0 - ri1);
    if denominator == 0.0 {
        return Err(ExtrapError::undetermined(
            "geometric_degenerate: 分母为 0（m 过小导致抵消）",
        ));
    }
    Ok(numerator / denominator)
}

/// 截断几何熵 `H = −ln(1−r) − ln(r)·E[Δ] + ln(1−r^{i+1})`。
pub fn truncated_geometric_entropy(m: f64, i: f64) -> Result<f64, ExtrapError> {
    let r = geo_r(m)?;
    let mean = truncated_geometric_mean(m, i)?;
    let ri1 = geo_pow(r, m, i + 1.0);
    Ok(-(1.0 - r).ln() - r.ln() * mean + (1.0 - ri1).ln())
}

/// 窗内质量 `M(D) = (1−r^{D+1})/(1−r^{i+1})`。
pub fn truncated_geometric_mass(m: f64, i: f64, d: f64) -> Result<f64, ExtrapError> {
    let r = geo_r(m)?;
    if d < 0.0 {
        return Err(ExtrapError::undetermined("d_negative: 质量窗 D ≥ 0"));
    }
    let rd1 = geo_pow(r, m, d + 1.0);
    let ri1 = geo_pow(r, m, i + 1.0);
    Ok((1.0 - rd1) / (1.0 - ri1))
}

/// 半质量距离 `D_{1/2} = −ln((1+r^{i+1})/2)/m − 1`。
pub fn half_mass_distance(m: f64, i: f64) -> Result<f64, ExtrapError> {
    let r = geo_r(m)?;
    let ri1 = geo_pow(r, m, i + 1.0);
    Ok(-((1.0 + ri1) / 2.0).ln() / m - 1.0)
}

/// 饱和长度 `L_sat = ceil(ln(2/ε)/m) − 1`。
pub fn saturation_length(m: f64, eps: f64) -> Result<u32, ExtrapError> {
    geo_r(m)?;
    if !(eps > 0.0 && eps < 2.0) {
        return Err(ExtrapError::undetermined(format!(
            "eps_out_of_range: ε={eps} 不在 (0,2)"
        )));
    }
    Ok(((2.0f64 / eps).ln() / m).ceil() as u32 - 1)
}

/// 训练/测试分布位移 `TV = 2(r^{i_t+1} − r^{i_x+1})/(1−r^{i_x+1})`。
pub fn tv_shift(m: f64, l_train: f64, l_test: f64) -> Result<f64, ExtrapError> {
    let r = geo_r(m)?;
    if l_train < 0.0 || l_test < 0.0 {
        return Err(ExtrapError::undetermined("length_negative: 长度必须 ≥ 0"));
    }
    let rt1 = geo_pow(r, m, l_train + 1.0);
    let rx1 = geo_pow(r, m, l_test + 1.0);
    Ok(2.0 * (rt1 - rx1) / (1.0 - rx1))
}

/// 零模型（均匀注意力）熵 `ln L`：数学定义唯一来源是公式 `length_null_entropy`，
/// 生产路径经求值器取值。
pub fn null_entropy(l: f64) -> Result<f64, ExtrapError> {
    if l <= 0.0 {
        return Err(ExtrapError::undetermined("length_nonpositive: L 必须为正"));
    }
    eval_scalar("length_null_entropy", &[atlas_formula::Value::Scalar(l)])
}

/// 零模型窗内质量 `(D+1)/L`：数学定义唯一来源是公式 `length_null_mass`，
/// 生产路径经求值器取值。
pub fn null_mass(d: f64, l: f64) -> Result<f64, ExtrapError> {
    if l <= 0.0 {
        return Err(ExtrapError::undetermined("length_nonpositive: L 必须为正"));
    }
    if d < 0.0 {
        return Err(ExtrapError::undetermined("d_negative: 质量窗 D ≥ 0"));
    }
    eval_scalar(
        "length_null_mass",
        &[
            atlas_formula::Value::Scalar(d),
            atlas_formula::Value::Scalar(l),
        ],
    )
}

/// 零模型 TV `2(1 − L_t/L_x)`：数学定义唯一来源是公式 `length_tv_null`，
/// 生产路径经求值器取值。
pub fn null_tv(l_train: f64, l_test: f64) -> Result<f64, ExtrapError> {
    if l_train <= 0.0 || l_test <= 0.0 {
        return Err(ExtrapError::undetermined("length_nonpositive: L 必须为正"));
    }
    eval_scalar(
        "length_tv_null",
        &[
            atlas_formula::Value::Scalar(l_train),
            atlas_formula::Value::Scalar(l_test),
        ],
    )
}

