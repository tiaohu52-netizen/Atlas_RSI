//! 观测谱 vs 解析参照的偏离判定：KS 距离、空模型标定与 verdict。
//!
//! 偏离统计量是 L1 实测（观测谱由调用方显式供给）；空模型标定（Monte Carlo 分位数）
//! 由调用方供给，本 crate 不生产。没有标定 ⇒ 任何"显著偏离"结论不成立（`undetermined`）。
//! 观测谱只接受升序或降序（乱序不猜）；显著性阈值 α 必须显式声明，不默认 0.05。

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
#[cfg(feature = "schema")]
use schemars::JsonSchema;

use crate::reference::{mp_support, SpectralReference};
use crate::SCHEMA_SPECTRAL_DEVIATION;
use crate::SpectralError;

/// 偏离统计量种类（声明轴，不是代码分支默认）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Statistic {
    /// KS 距离 `sup_x |F_emp(x) - F_ref(x)|`（原子感知）。
    Ks,
    /// 二阶矩 z 分数（需 `null_calibration.m2`）。
    MomentZ,
    /// BBP 孤点判据（需 `null_calibration.spike`）。
    Spike,
}

/// 空模型标定：`null_ks` / `null_m2` / `spike` 分别是空模型下的 KS 距离、
/// 二阶矩 z 与 BBP 孤点统计量样本；每个统计量只读自己的标定，不互相代用。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct Calibration {
    /// 空模型 KS 距离样本（Monte Carlo 分位数用）。
    #[serde(default)]
    pub null_ks: Vec<f64>,
    /// 空模型二阶矩 z 样本。
    #[serde(default)]
    pub null_m2: Vec<f64>,
    /// 空模型 BBP 孤点统计量样本（`Spike` 专用；缺失 ⇒ 该统计量不可判）。
    #[serde(default)]
    pub spike: Vec<f64>,
}

/// 偏离判定请求（`atlas.spectral_deviation_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct DeviationRequest {
    /// 解析参照（必填；缺失 ⇒ `missing`）。
    #[serde(default)]
    pub reference: Option<SpectralReference>,
    /// 观测谱（升序或降序；缺失 ⇒ `missing`，不猜）。
    #[serde(default)]
    pub observation: Option<Vec<f64>>,
    /// 统计量种类（缺省按 `ks`，但显式声明优先）。
    #[serde(default)]
    pub statistic: Option<Statistic>,
    /// 空模型标定（缺失 ⇒ `undetermined(no_null_calibration)`）。
    #[serde(default)]
    pub null_calibration: Option<Calibration>,
    /// 显著性阈值 α（声明值；缺失 ⇒ `undetermined`，不默认 0.05）。
    #[serde(default)]
    pub alpha: Option<f64>,
}

/// 偏离判定产物（`atlas.spectral_deviation/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct SpectralDeviation {
    /// 固定为 [`schema::SCHEMA_SPECTRAL_DEVIATION`]。
    pub schema: String,
    /// 统计量名字（`spectral_ks` / `lss_z` / `bbp_outlier`）。
    pub statistic: String,
    /// 统计量数值。
    pub statistic_value: f64,
    /// 空模型标定下的 p 值。
    pub p_value: f64,
    /// `consistent` / `deviates` / `undetermined` / `missing`。
    pub verdict: String,
    /// 非 consistent/deviates 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 标定样本数。
    pub calibration_n: usize,
    /// 公式 id + 输入来源；统计量是实测，标定是 L2。
    pub provenance: Value,
}

/// KS 距离 `sup_x |F_emp(x) - F_ref(x)|`（原子感知）。
///
/// 按定义在观测谱的经验 CDF 上取上确界：并列值按整组跳变计入（`0` 处秩亏的
/// 多个零特征值是同一跳变，不是多次半格）；左极限的参照值取 `0`（MP 唯一的
/// 原子在 `0`，其下方无质量）。观测谱不要求有序：ECDF 与排列无关。
pub fn ks_distance(eigs: &[f64], gamma: f64, sigma2: f64) -> Result<f64, SpectralError> {
    let p = eigs.len();
    if p == 0 {
        return Err(SpectralError::missing("观测谱为空"));
    }
    mp_support(gamma, sigma2)?;
    if eigs.iter().any(|value| !value.is_finite()) {
        return Err(SpectralError::undetermined(
            "observation_non_finite: 观测谱含非有限值",
        ));
    }
    let mut sorted = eigs.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut distance = 0.0f64;
    let mut start = 0usize;
    while start < p {
        let mut end = start;
        while end + 1 < p && sorted[end + 1] == sorted[start] {
            end += 1;
        }
        let x = sorted[start];
        let f = crate::reference::mp_cdf(x, gamma, sigma2);
        let f_below = if x > 0.0 { f } else { 0.0 };
        let upper = (end + 1) as f64 / p as f64;
        let lower = start as f64 / p as f64;
        distance = distance.max((upper - f).abs()).max((lower - f_below).abs());
        start = end + 1;
    }
    Ok(distance)
}

/// 观测谱排序口径：契约只接受升序或降序。降序显式反转，乱序不猜、直接不判。
fn ordered_observation(values: &[f64]) -> Result<Vec<f64>, SpectralError> {
    if values.is_empty() {
        return Err(SpectralError::missing("观测谱为空"));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(SpectralError::undetermined(
            "observation_non_finite: 观测谱含非有限值",
        ));
    }
    let ascending = values.windows(2).all(|pair| pair[0] <= pair[1]);
    let descending = values.windows(2).all(|pair| pair[0] >= pair[1]);
    if ascending {
        Ok(values.to_vec())
    } else if descending {
        Ok(values.iter().rev().copied().collect())
    } else {
        Err(SpectralError::undetermined(
            "observation_unsorted: 观测谱既非升序也非降序；排序口径未声明，不猜",
        ))
    }
}

/// 偏离判定契约：`reference`/`observation`/`calibration` 任一缺失都产出
/// `Missing`/`Undetermined`，不猜、不用默认值。
pub fn evaluate_deviation(
    request: &DeviationRequest,
) -> Result<SpectralDeviation, SpectralError> {
    let reference = request.reference.as_ref().ok_or_else(|| {
        SpectralError::missing("reference_absent: 解析参照未提供")
    })?;
    let observation = request.observation.as_ref().ok_or_else(|| {
        SpectralError::missing("observation_absent: 观测谱未提供，任何偏离结论不成立")
    })?;
    let statistic = request.statistic.unwrap_or(Statistic::Ks);
    let calibration = request.null_calibration.as_ref().ok_or_else(|| {
        SpectralError::undetermined(
            "null_calibration_absent: 只有参照与观测，但缺空模型标定，显著性不可判",
        )
    })?;

    let observation = ordered_observation(observation)?;
    let alpha = match request.alpha {
        Some(value) if value.is_finite() && value > 0.0 && value < 1.0 => value,
        Some(value) => {
            return Err(SpectralError::undetermined(format!(
                "alpha_invalid: 显著性阈值 α={value} 必须在 (0,1)"
            )))
        }
        None => {
            return Err(SpectralError::undetermined(
                "alpha_absent: 显著性阈值 α 未声明，不默认 0.05",
            ))
        }
    };

    let (name, value) = match statistic {
        Statistic::Ks => {
            if calibration.null_ks.is_empty() {
                return Err(SpectralError::undetermined(
                    "null_calibration_absent: 缺 null_ks 标定",
                ));
            }
            ("spectral_ks", ks_distance(&observation, reference.gamma, reference.sigma2)?)
        }
        Statistic::MomentZ => {
            if calibration.null_m2.is_empty() {
                return Err(SpectralError::undetermined(
                    "null_calibration_absent: 缺 null_m2 标定",
                ));
            }
            let m2 = observation.iter().map(|x| x * x).sum::<f64>() / observation.len() as f64;
            let mean = calibration.null_m2.iter().sum::<f64>() / calibration.null_m2.len() as f64;
            let var = {
                let n = calibration.null_m2.len() as f64;
                let sum_sq: f64 = calibration.null_m2.iter().map(|v| (v - mean) * (v - mean)).sum();
                if n > 1.0 { sum_sq / (n - 1.0) } else { 0.0 }
            };
            let se = (var / calibration.null_m2.len() as f64).sqrt();
            if se == 0.0 {
                return Err(SpectralError::undetermined(
                    "null_calibration_degenerate: null_m2 样本无离散度，z 分数不可定义",
                ));
            }
            ("lss_z", (m2 - mean) / se)
        }
        Statistic::Spike => {
            if calibration.spike.is_empty() {
                return Err(SpectralError::undetermined(
                    "null_calibration_absent: 缺 spike 标定（BBP 统计量不能用二阶矩 null 代用）",
                ));
            }
            // BBP 孤点判据：最大特征值相对 bulk 边缘的位置。
            let edge = (1.0 + reference.gamma.sqrt()).powi(2) * reference.sigma2;
            let max_eig = observation
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max);
            ("bbp_outlier", max_eig / edge)
        }
    };

    let samples = match statistic {
        Statistic::Ks => &calibration.null_ks,
        Statistic::MomentZ => &calibration.null_m2,
        Statistic::Spike => &calibration.spike,
    };
    let exceed = samples.iter().filter(|&&v| v >= value).count();
    let p_value = (1.0 + exceed as f64) / (samples.len() as f64 + 1.0);
    let verdict = if p_value < alpha {
        "deviates"
    } else {
        "consistent"
    };

    Ok(SpectralDeviation {
        schema: SCHEMA_SPECTRAL_DEVIATION.into(),
        statistic: name.into(),
        statistic_value: value,
        p_value,
        verdict: verdict.into(),
        reason: None,
        calibration_n: samples.len(),
        provenance: json!({
            "estimator": crate::ESTIMATOR_ANALYTIC_NULL_MODEL,
            "statistic": name,
            "alpha": alpha,
            "observation_order": "ascending",
            "source": "explicit_observation_measurement",
            "calibration_source": "null_model_monte_carlo",
            "reference_family": reference.family,
            "note": "统计量是 L1 实测；标定是 L2；与统计/算术分量分列 estimator",
        }),
    })
}

#[cfg(test)]
mod tests;
