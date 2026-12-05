//! Marchenko–Pastur 解析参照：支撑、密度、CDF、矩、BBP 尖峰、Johnstone 中心化。
//!
//! 数学定义来自 K9 报告（`research/kseries_20261107/K9/`，文献见该报告 §1）：
//! Marchenko–Pastur (1967)、Silverstein (1995)、Baik–Ben Arous–Péché (2005)、
//! Johnstone (2001)。闭式量（支撑 / 原子 / 矩 / 密度 / BBP）是
//! `formulas/spectral.atlas` 的登记行，本模块经 `atlas_compute::eval_scalar` 取值；
//! Johnstone 中心化与非闭式数值求积（MP CDF / KS）是本模块的纯函数。
//!
//! 本模块只做纯算术与数值求积，不读任何矩阵 payload。

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
#[cfg(feature = "schema")]
use schemars::JsonSchema;

use atlas_formula::Value as FormulaValue;

use crate::SCHEMA_SPECTRAL_REFERENCE;
use crate::SpectralError;

const PI: f64 = std::f64::consts::PI;
/// Simpson 求积区间数（偶数）。口径常数写在这里而不是公式里：它是求积精度，不是数学定义。
const CDF_INTERVALS: usize = 4000;

/// 闭式量的唯一求值入口：公式 id → 公共执行切片 `atlas_compute::eval_scalar`。
fn eval_formula(name: &str, args: &[f64]) -> Result<f64, SpectralError> {
    let values: Vec<FormulaValue> = args.iter().copied().map(FormulaValue::Scalar).collect();
    atlas_compute::eval_scalar(name, &values).map_err(SpectralError::from)
}

/// 解析参照请求（`atlas.spectral_reference_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct ReferenceRequest {
    /// 维度比 `gamma = p/n`；缺失 ⇒ `missing`。
    #[serde(default)]
    pub gamma: Option<f64>,
    /// 条目方差 `sigma^2`；缺失 ⇒ `missing`（不得用默认 1 顶替）。
    #[serde(default)]
    pub sigma2: Option<f64>,
    /// 总体谱分布 `H` 的声明（离散/连续）；MP 是 `H` 显式声明为 `delta_{sigma^2}` 时的特例。
    #[serde(default)]
    pub population_spectrum: Option<Value>,
    /// 矩条件声明（`mu4` / `variance_finite`）；`variance_finite=false` ⇒ `undetermined(heavy_tail)`。
    #[serde(default)]
    pub moment_decl: Option<Value>,
    /// 归一化约定（`trace_over_p` / ...）；记录进 provenance，不写死默认。
    #[serde(default)]
    pub normalization: Option<String>,
    /// 样本数（有限 n 修正用；缺失时有限 n 项不产出）。
    #[serde(default)]
    pub n: Option<u64>,
    /// 特征数（有限 n 修正用）。
    #[serde(default)]
    pub p: Option<u64>,
}

/// 解析参照产物（`atlas.spectral_reference/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct SpectralReference {
    /// 固定为 [`schema::SCHEMA_SPECTRAL_REFERENCE`]。
    pub schema: String,
    /// 参照族；本轮只有 `marchenko_pastur`。
    pub family: String,
    /// 维度比 `gamma = p/n`。
    pub gamma: f64,
    /// 条目方差 `sigma^2`。
    pub sigma2: f64,
    /// 支撑下端 `a = sigma^2 (1 - sqrt(gamma))^2`。
    pub support_a: f64,
    /// 支撑上端 `b = sigma^2 (1 + sqrt(gamma))^2`。
    pub support_b: f64,
    /// `0` 处原子质量 `max(0, 1 - 1/gamma)`；`gamma <= 1` 时为 0。
    pub atom_at_zero: f64,
    /// 零阶矩（总质量，恒为 1）。
    pub moment0: f64,
    /// 一阶矩 `int x rho = sigma^2`。
    pub moment1: f64,
    /// 二阶矩 `int x^2 rho = sigma^4 (1 + gamma)`。
    pub moment2: f64,
    /// `ready` 或 `undetermined`（参照本身可算，但矩条件不成立）。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源（声明/推导），不写"来自模型测量"。
    pub provenance: Value,
}

impl SpectralReference {
    /// MP 密度；支撑外为 0；`x=0, gamma=1` 时为 `+inf`（`x^{-1/2}` 奇异）。
    pub fn density(&self, x: f64) -> Result<f64, SpectralError> {
        mp_density(x, self.gamma, self.sigma2)
    }

    /// MP 完整 CDF（含 `gamma>1` 时 `0` 处原子）。
    pub fn cdf(&self, x: f64) -> f64 {
        mp_cdf(x, self.gamma, self.sigma2)
    }
}

/// MP 支撑 `[a, b]` 与 `0` 处原子质量。
pub fn mp_support(gamma: f64, sigma2: f64) -> Result<(f64, f64, f64), SpectralError> {
    if !gamma.is_finite() {
        return Err(SpectralError::undetermined(format!(
            "gamma 非有限值: {gamma}"
        )));
    }
    if !sigma2.is_finite() {
        return Err(SpectralError::undetermined(format!(
            "sigma2 非有限值: {sigma2}"
        )));
    }
    if gamma <= 0.0 {
        return Err(SpectralError::undetermined(format!(
            "gamma 必须 > 0，收到 {gamma}"
        )));
    }
    if sigma2 <= 0.0 {
        return Err(SpectralError::undetermined(format!(
            "sigma2 必须 > 0，收到 {sigma2}"
        )));
    }
    let a = eval_formula("spectral_mp_support_a", &[gamma, sigma2])?;
    let b = eval_formula("spectral_mp_support_b", &[gamma, sigma2])?;
    let atom = eval_formula("spectral_rank_atom", &[gamma])?;
    Ok((a, b, atom))
}

/// MP 密度；支撑外为 0；`x=0, gamma=1` 时返回 `+inf`（`x^{-1/2}` 奇异）。
///
/// 密度取自 `spectral_mp_density` 登记行；`x=0, gamma=1` 的极限由本函数显式给出
/// （公式求值在该点为 `0/0`）。
pub fn mp_density(x: f64, gamma: f64, sigma2: f64) -> Result<f64, SpectralError> {
    let (a, b, _) = mp_support(gamma, sigma2)?;
    if x < a || x > b {
        return Ok(0.0);
    }
    if x == 0.0 {
        return Ok(if gamma == 1.0 { f64::INFINITY } else { 0.0 });
    }
    eval_formula("spectral_mp_density", &[x, gamma, sigma2])
}

/// `gamma=1, sigma^2=1` 的 MP CDF 闭式（手算可复现）：
/// `F(x) = (2/pi) arcsin(sqrt(x)/2) + sqrt(x(4-x))/(2 pi)`。
pub fn mp_cdf_gamma1(x: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else if x >= 4.0 {
        1.0
    } else {
        (2.0 / PI) * (x.sqrt() / 2.0).asin() + (x * (4.0 - x)).sqrt() / (2.0 * PI)
    }
}

/// `theta` 替换被积函数（用于 Simpson 求积，消端点奇异）。
///
/// `rho(x) dx/dphi = (b-a)^2 s^2 c^2 / (pi gamma sigma^2 x)`，其中
/// `x = a + (b-a) s^2`；`sigma^2` 必须显式给出——支撑端点已含 `sigma^2` 缩放，
/// 漏掉它会让 CDF 在 `sigma^2 != 1` 时整体缩水。
fn mp_integrand_theta(phi: f64, a: f64, b: f64, gamma: f64, sigma2: f64) -> f64 {
    let s = phi.sin();
    let c = phi.cos();
    let denom = PI * gamma * sigma2 * (a + (b - a) * s * s);
    if denom == 0.0 {
        // `a=0` 且 `phi=0` 的极限：被积函数趋于 `b/(pi gamma sigma^2)`（有限，非 0/0）。
        return b / (PI * gamma * sigma2);
    }
    (b - a) * (b - a) * s * s * c * c / denom
}

/// 一般 `gamma` 的 MP 连续部分 CDF（Simpson 求积，`theta` 替换消端点奇异）。
///
/// 连续部分的质量是 `min(1, 1/gamma)`：`gamma > 1` 时余下质量在 `0` 处原子，
/// `gamma <= 1` 时连续部分就是全部质量。调用方要整条 CDF 时自行加上原子。
pub fn mp_cdf_continuous_general(x: f64, a: f64, b: f64, gamma: f64, sigma2: f64) -> f64 {
    mp_cdf_continuous_general_with(x, a, b, gamma, sigma2, CDF_INTERVALS)
}

/// 同 [`mp_cdf_continuous_general`]，求积区间数由调用方给出（口径参数）。
fn mp_cdf_continuous_general_with(
    x: f64,
    a: f64,
    b: f64,
    gamma: f64,
    sigma2: f64,
    n_intervals: usize,
) -> f64 {
    if x <= a {
        return 0.0;
    }
    if x >= b {
        return (1.0 / gamma).min(1.0);
    }
    let theta = ((x - a) / (b - a)).sqrt().asin();
    let n = if n_intervals % 2 == 0 {
        n_intervals
    } else {
        n_intervals + 1
    };
    let h = theta / n as f64;
    let mut sum = mp_integrand_theta(0.0, a, b, gamma, sigma2)
        + mp_integrand_theta(theta, a, b, gamma, sigma2);
    for i in 1..n {
        let phi = i as f64 * h;
        let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * mp_integrand_theta(phi, a, b, gamma, sigma2);
    }
    sum * h / 3.0
}

/// MP 完整 CDF（含 `gamma>1` 时 `0` 处原子）。
pub fn mp_cdf(x: f64, gamma: f64, sigma2: f64) -> f64 {
    if (gamma - 1.0).abs() < 1e-15 && (sigma2 - 1.0).abs() < 1e-15 {
        return mp_cdf_gamma1(x);
    }
    let (a, b, atom) = match mp_support(gamma, sigma2) {
        Ok(v) => v,
        Err(_) => return f64::NAN,
    };
    if x < 0.0 {
        return 0.0;
    }
    if x < a {
        return atom;
    }
    atom + mp_cdf_continuous_general(x, a, b, gamma, sigma2)
}

/// MP 矩 `int x^k rho(x) dx`：`k=0,1,2` 用闭式；`k>=3` 用 Simpson。
pub fn mp_moment(k: u32, gamma: f64, sigma2: f64) -> Result<f64, SpectralError> {
    let (a, b, _) = mp_support(gamma, sigma2)?;
    match k {
        0 => Ok(1.0),
        1 => eval_formula("spectral_mp_moment1", &[gamma, sigma2]),
        2 => eval_formula("spectral_mp_moment2", &[gamma, sigma2]),
        _ => {
            let n = CDF_INTERVALS;
            let h = (b - a) / n as f64;
            let mut sum = 0.0;
            for i in 0..=n {
                let x = a + i as f64 * h;
                let rho = mp_density(x, gamma, sigma2)?;
                let weight = match i {
                    0 => 1.0,
                    i if i == n => 1.0,
                    i if i % 2 == 1 => 4.0,
                    _ => 2.0,
                };
                if rho.is_finite() {
                    sum += weight * x.powi(k as i32) * rho;
                }
            }
            Ok(sum * h / 3.0)
        }
    }
}

/// 有限 `n` 精确二阶矩：`E[tr(S^2)]/p = sigma^4 (1+gamma) + (mu4 - 2 sigma^4)/n`。
pub fn wishart_exact_m2(n: u64, p: u64, sigma2: f64, mu4: f64) -> Result<f64, SpectralError> {
    if n == 0 {
        return Err(SpectralError::missing("n=0：无样本"));
    }
    let gamma = p as f64 / n as f64;
    let moment2 = mp_moment(2, gamma, sigma2)?;
    Ok(moment2 + (mu4 - 2.0 * sigma2 * sigma2) / n as f64)
}

/// BBP 尖峰极限：`alpha > 1+sqrt(gamma)` 时 `alpha + gamma alpha/(alpha-1)`，
/// 否则回到 bulk 边缘 `(1+sqrt(gamma))^2`。返回 `(极限值, 是否出孤点)`。
pub fn bbp_limit(alpha: f64, gamma: f64) -> Result<(f64, bool), SpectralError> {
    if !(alpha.is_finite() && gamma.is_finite()) || gamma <= 0.0 {
        return Err(SpectralError::undetermined(format!(
            "alpha={alpha}, gamma={gamma} 不适用"
        )));
    }
    let threshold = 1.0 + gamma.sqrt();
    if alpha <= threshold {
        // bulk 分支的极限就是单位方差 MP 支撑上端（公式注释同一口径）。
        return Ok((
            eval_formula("spectral_mp_support_b", &[gamma, 1.0])?,
            false,
        ));
    }
    Ok((
        eval_formula("spectral_bbp_limit", &[alpha, gamma])?,
        true,
    ))
}

/// Johnstone (2001) 有限 `n` 中心化与尺度：`lambda_max ~ mu_np + sigma_np * TW`。
pub fn johnstone_centering(n: u64, p: u64) -> Result<(f64, f64), SpectralError> {
    if n < 2 || p < 1 {
        return Err(SpectralError::missing(format!(
            "n={n}, p={p} 不足以定义中心化"
        )));
    }
    let sn = (n as f64 - 1.0).sqrt();
    let sp = (p as f64).sqrt();
    let mu = (sn + sp).powi(2) / n as f64;
    let sigma = (sn + sp) * (1.0 / sn + 1.0 / sp).powf(1.0 / 3.0) / n as f64;
    Ok((mu, sigma))
}

/// 由请求产出解析参照；缺输入/矩条件不成立时产出带原因的三态。
pub fn evaluate_reference(request: &ReferenceRequest) -> Result<SpectralReference, SpectralError> {
    let gamma = request.gamma.ok_or_else(|| {
        SpectralError::missing("gamma_absent: 维度比 p/n 未声明，MP 参照不适用")
    })?;
    let sigma2 = request.sigma2.ok_or_else(|| {
        SpectralError::missing("sigma2_absent: 条目方差未声明（不得用默认 1 顶替）")
    })?;
    let (a, b, atom) = mp_support(gamma, sigma2)?;

    // 矩条件：无限方差 ⇒ MP 参照不适用（ESD 不收敛到 MP）。
    if let Some(decl) = &request.moment_decl {
        if decl.get("variance_finite").and_then(Value::as_bool) == Some(false) {
            return Err(SpectralError::undetermined(
                "heavy_tail: variance_finite=false ⇒ MP 参照不适用（ESD 不收敛到 MP）",
            ));
        }
    }
    // 总体谱分布：MP 只在 H = delta_{sigma^2} 时成立；显式声明别的 H ⇒ 需要 Silverstein 不动点。
    if let Some(Value::Object(decl)) = &request.population_spectrum {
        let is_delta = decl
            .get("kind")
            .and_then(Value::as_str)
            .map(|k| k == "delta" || k == "point_mass")
            .unwrap_or(false);
        if !is_delta {
            return Err(SpectralError::undetermined(
                "population_spectrum_not_delta: 声明的 H 不是 delta_{sigma^2} ⇒ MP 不适用，需 Silverstein 方程",
            ));
        }
    }

    let moment0 = mp_moment(0, gamma, sigma2)?;
    let moment1 = mp_moment(1, gamma, sigma2)?;
    let moment2 = mp_moment(2, gamma, sigma2)?;

    let mut provenance = json!({
        "estimator": crate::ESTIMATOR_ANALYTIC_NULL_MODEL,
        "family": "marchenko_pastur",
        "source": "formula_derivation",
        "evaluator": "atlas_formula",
        "formulas": [
            "spectral_mp_support_a", "spectral_mp_support_b", "spectral_rank_atom",
            "spectral_mp_moment1", "spectral_mp_moment2", "spectral_mp_density",
            "spectral_bbp_limit",
        ],
        "formula_bindings": {
            "support_a": "spectral_mp_support_a",
            "support_b": "spectral_mp_support_b",
            "atom_at_zero": "spectral_rank_atom",
            "moment1": "spectral_mp_moment1",
            "moment2": "spectral_mp_moment2",
        },
        "inputs": "declared",
        "literature": [
            "Marchenko-Pastur (1967), doi:10.1070/sm1967v001n04abeh001994",
            "Johnstone (2001), doi:10.1214/aos/1009210544",
            "Baik-Ben Arous-Peche (2005), doi:10.1214/009117905000000233",
        ],
    });
    if let Some(normalization) = &request.normalization {
        provenance["normalization"] = Value::String(normalization.clone());
    }
    if let Some(decl) = &request.moment_decl {
        provenance["moment_decl"] = decl.clone();
    }
    if let Some(n) = request.n {
        provenance["n"] = json!(n);
    }
    if let Some(p) = request.p {
        provenance["p"] = json!(p);
    }

    Ok(SpectralReference {
        schema: SCHEMA_SPECTRAL_REFERENCE.into(),
        family: "marchenko_pastur".into(),
        gamma,
        sigma2,
        support_a: a,
        support_b: b,
        atom_at_zero: atom,
        moment0,
        moment1,
        moment2,
        status: "ready".into(),
        reason: None,
        provenance,
    })
}

#[cfg(test)]
mod tests;
