//! 归一化与残差流动力学：Pre-Norm 方差递推、失稳阈值与尺度不变性。
//!
//! 数学定义来自 K4 报告（`research/kseries_20261107/K4/`，文献见该报告 §1）：
//! Ba et al. (2016, Layer Normalization)、Xiong et al. (2020, On the Normalization)、
//! Cai et al. (2021, UN）等。闭式量同时登记在公式语言里（`formulas/normdyn.atlas`）。
//!
//! 本模块只做纯算术，不读任何矩阵 payload。

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
#[cfg(feature = "schema")]
use schemars::JsonSchema;

use crate::{NormdynError, SCHEMA_RESIDUAL_RECURRENCE};

/// 归一化数学定义 + 动力学假设声明（`atlas.norm_dynamics/1`，L0 对象）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct NormDynamics {
    /// 固定为 [`crate::SCHEMA_NORM_DYNAMICS`]。
    pub schema: String,
    /// 归一化是否减均值（LN=true，RMSNorm=false）；缺 ⇒ `missing`，不按名字补全。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recentering: Option<bool>,
    /// 是否除 RMS/std（LN/RMSNorm=true）；缺 ⇒ `missing`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rescale: Option<bool>,
    /// 数值稳定项 `ε`；`0` 是数学特例（精确尺度不变），不是默认值。
    pub epsilon: f64,
    /// 可学习缩放 `γ`；缺 ⇒ `missing`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamma: Option<f64>,
    /// 层数 `L`（来自 `weights.structure` 或声明）；缺 ⇒ `missing`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_layers: Option<u64>,
    /// 残差缩放 `c_l`（声明值）；缺 ⇒ `missing`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_scale: Option<Vec<f64>>,
    /// 增量方差 `f_l² = E[F_l(N(x_l))_i²]`（声明或实测）；缺 ⇒ `missing`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub increment_variance: Option<Vec<f64>>,
    /// 初始残差方差 `v0 > 0`；缺 ⇒ `missing`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v0: Option<f64>,
    /// 递推假设 A1–A4 的显式声明（`true` / `false` / `"unknown"`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assumptions: Option<Value>,
    /// 工程爆炸阈值上限（**输入，不是常量**）；缺失 ⇒ `explosion_depth = missing`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v_max: Option<f64>,
}

/// 残差流方差递推产物（`atlas.residual_recurrence/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct ResidualRecurrence {
    /// 固定为 [`crate::SCHEMA_RESIDUAL_RECURRENCE`]。
    pub schema: String,
    /// 方差轨迹 `v_l`（`l = 0..L`）。
    #[serde(default)]
    pub variance_trajectory: Vec<f64>,
    /// 层 `L` 的方差。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_variance: Option<f64>,
    /// 相对增量 `(v_L − v0)/v0`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative_increment: Option<f64>,
    /// 层 `L` 的信噪比 `v_L / (v_L − v0)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snr: Option<f64>,
    /// 爆炸深度（`v_max` 在位时）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explosion_depth: Option<u64>,
    /// 尺度不变性间隙（显式向量 `x`；synthetic-only）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_invariance_gap: Option<f64>,
    /// 尺度偏差界 `D_ε`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_invariance_bound: Option<f64>,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default)]
    pub reasons: Vec<String>,
    /// 公式 id + 输入来源；不写「来自模型测量」。
    pub provenance: Value,
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, NormdynError> {
    atlas_compute::eval_scalar(name, args).map_err(NormdynError::from)
}

impl From<atlas_compute::ExecFailure> for NormdynError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        NormdynError::Undetermined(failure.reason().to_string())
    }
}

/// Pre-Norm 方差递推闭式 `v_L = v0 + Σ_l c_l² f_l²`：数学定义唯一来源是公式
/// `norm_pre_norm_variance`，生产路径经求值器取值（数组归约不再是本 crate 的算式）。
pub fn pre_norm_variance(
    v0: f64,
    residual_scale: &[f64],
    increment_variance: &[f64],
) -> Result<f64, NormdynError> {
    if v0 <= 0.0 {
        return Err(NormdynError::missing(format!(
            "v0_invalid: v0={v0} 必须 > 0"
        )));
    }
    if residual_scale.len() != increment_variance.len() {
        return Err(NormdynError::missing(format!(
            "length_mismatch: c_l 有 {} 项，f_l² 有 {} 项",
            residual_scale.len(),
            increment_variance.len()
        )));
    }
    eval_scalar(
        "norm_pre_norm_variance",
        &[
            atlas_formula::Value::Scalar(v0),
            atlas_formula::Value::Vector(residual_scale.to_vec()),
            atlas_formula::Value::Vector(increment_variance.to_vec()),
        ],
    )
}

/// Post-Norm 方差：`ε=0` 且 `γ=1` 时恒为 1（精确尺度不变）；否则 `undetermined`。
pub fn post_norm_variance(epsilon: f64, gamma: Option<f64>) -> Result<f64, NormdynError> {
    if epsilon == 0.0 && gamma.unwrap_or(1.0) == 1.0 {
        Ok(1.0)
    } else {
        Err(NormdynError::undetermined(format!(
            "epsilon_not_negligible: ε={epsilon}, γ={} ⇒ Post-Norm 方差不恒为 1",
            gamma.map(|g| g.to_string()).unwrap_or_else(|| "missing".into())
        )))
    }
}

/// 爆炸深度 `ceil((v_max − v0)/c2f2)`（`c2f2 > 0`；否则 `missing`）。
pub fn explosion_depth(v0: f64, c2f2: f64, v_max: f64) -> Result<u64, NormdynError> {
    if c2f2 <= 0.0 {
        return Err(NormdynError::missing(format!(
            "c2f2_non_positive: c²f²={c2f2} ≤ 0 ⇒ 爆炸深度无定义"
        )));
    }
    if v_max <= v0 {
        return Ok(0);
    }
    Ok(((v_max - v0) / c2f2).ceil() as u64)
}

/// Pre-Norm 信噪比 `l + v0/c2f2`：数学定义唯一来源是公式 `norm_snr_pre`。
pub fn snr_pre(l: f64, v0: f64, c2f2: f64) -> Result<f64, NormdynError> {
    if c2f2 <= 0.0 {
        return Err(NormdynError::missing(format!(
            "c2f2_non_positive: c²f²={c2f2} ≤ 0"
        )));
    }
    eval_scalar(
        "norm_snr_pre",
        &[
            atlas_formula::Value::Scalar(l),
            atlas_formula::Value::Scalar(v0),
            atlas_formula::Value::Scalar(c2f2),
        ],
    )
}

/// Post-Norm 信噪比 `1/c2f2`：数学定义唯一来源是公式 `norm_snr_post`。
pub fn snr_post(c2f2: f64) -> Result<f64, NormdynError> {
    if c2f2 <= 0.0 {
        return Err(NormdynError::missing(format!(
            "c2f2_non_positive: c²f²={c2f2} ≤ 0"
        )));
    }
    eval_scalar("norm_snr_post", &[atlas_formula::Value::Scalar(c2f2)])
}

/// 由声明产出残差流方差递推；缺输入/假设违反时产出带原因的三态。
pub fn evaluate_norm_dynamics(
    declaration: &NormDynamics,
) -> Result<ResidualRecurrence, NormdynError> {
    // 必需声明：缺哪个都不猜。
    let recentering = declaration.recentering.ok_or_else(|| {
        NormdynError::missing("recentering_absent: 归一化是否减均值未声明（不按名字补全）")
    })?;
    let rescale = declaration.rescale.ok_or_else(|| {
        NormdynError::missing("rescale_absent: 归一化是否除 RMS/std 未声明")
    })?;
    let n_layers = declaration
        .n_layers
        .ok_or_else(|| NormdynError::missing("n_layers_absent: 层数未声明（weights.structure 可生产）"))?;
    let residual_scale = declaration
        .residual_scale
        .clone()
        .ok_or_else(|| NormdynError::missing("residual_scale_absent: 残差缩放 c_l 未声明"))?;
    let increment_variance = declaration
        .increment_variance
        .clone()
        .ok_or_else(|| NormdynError::missing("increment_variance_absent: f_l² 未声明（L2 实测可生产）"))?;
    let v0 = declaration
        .v0
        .ok_or_else(|| NormdynError::missing("v0_absent: 初始残差方差未声明"))?;

    // 层数与逐层向量必须一一对应：长度不符时 `zip` 会静默截断，绝不能这样递推。
    let n = n_layers as usize;
    if n == 0 {
        return Err(NormdynError::undetermined("n_layers_zero: 层数必须 ≥ 1"));
    }
    if residual_scale.len() != n {
        return Err(NormdynError::undetermined(format!(
            "residual_scale_length_mismatch: len={} != n_layers={n}",
            residual_scale.len()
        )));
    }
    if increment_variance.len() != n {
        return Err(NormdynError::undetermined(format!(
            "increment_variance_length_mismatch: len={} != n_layers={n}",
            increment_variance.len()
        )));
    }

    // 假设 A1–A4：任一 unknown/false ⇒ undetermined。
    let mut reasons: Vec<String> = Vec::new();
    if let Some(Value::Object(assumptions)) = &declaration.assumptions {
        for id in ["A1", "A2", "A3", "A4"] {
            match assumptions.get(id).and_then(Value::as_str) {
                Some("true") | Some("holds") => {}
                Some("unknown") => reasons.push(format!("assumption_unknown: {id} 未声明")),
                Some("false") | Some("violated") => {
                    reasons.push(format!("{id}_violated: 递推假设被声明为不成立"))
                }
                Some(other) => reasons.push(format!("{id}_invalid: 无法解析的声明 `{other}`")),
                None => reasons.push(format!("assumption_unknown: {id} 未声明")),
            }
        }
    } else {
        reasons.push("assumptions_absent: A1–A4 未声明".into());
    }

    let mut recurrence = ResidualRecurrence {
        schema: SCHEMA_RESIDUAL_RECURRENCE.into(),
        variance_trajectory: Vec::new(),
        final_variance: None,
        relative_increment: None,
        snr: None,
        explosion_depth: None,
        scale_invariance_gap: None,
        scale_invariance_bound: None,
        status: "ready".into(),
        reasons: Vec::new(),
        provenance: json!({
            "estimator": crate::ESTIMATOR_NORM_DYNAMICS,
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "relative_increment": "norm_relative_increment",
                "snr": "norm_final_snr",
                "scale_invariance_bound": "norm_scale_deviation_bound",
                "final_variance": "norm_pre_norm_variance",
            },
            "inputs": "declared",
            "recentering": recentering,
            "rescale": rescale,
            "note": "相对增量/层 L 信噪比/尺度偏差界/闭式终值经公式求值器；variance_trajectory 是\
                     逐层迭代递推、explosion_depth 需 ceil 内核、\
                     post_norm_variance 是 ε=0∧γ=1 的条件恒等判定，均非闭式标量公式量，留在 Rust 纯函数",
        }),
    };

    // 方差轨迹：逐层前缀和 v_{l+1} = v_l + c_l² f_l²（公式语言无 cumsum 内核，轨迹留在
    // Rust；它只是递推的逐层展示，闭式终值必须来自公式库）。
    let mut trajectory = Vec::with_capacity(n_layers as usize + 1);
    let mut v = v0;
    trajectory.push(v);
    for (c, f2) in residual_scale.iter().zip(increment_variance.iter()) {
        v += c * c * f2;
        trajectory.push(v);
    }
    recurrence.variance_trajectory = trajectory;
    // 闭式终值 v_L = v0 + Σ c_l² f_l²：数学定义唯一来源是公式 norm_pre_norm_variance。
    let final_v = pre_norm_variance(v0, &residual_scale, &increment_variance)?;
    recurrence.final_variance = Some(final_v);
    if v0 != 0.0 {
        // 相对增量 (v_L − v0)/v0：数学定义唯一来源是公式 norm_relative_increment。
        match eval_scalar(
            "norm_relative_increment",
            &[atlas_formula::Value::Scalar(final_v), atlas_formula::Value::Scalar(v0)],
        ) {
            Ok(ri) => recurrence.relative_increment = Some(ri),
            Err(error) => reasons.push(error.reason().to_string()),
        }
    }
    let last_c2f2 = residual_scale
        .last()
        .zip(increment_variance.last())
        .map(|(c, f2)| c * c * f2);
    if let Some(c2f2) = last_c2f2 {
        if c2f2 > 0.0 && final_v > c2f2 {
            // 层 L 信噪比 v_L/(v_L − c²f²)：数学定义唯一来源是公式 norm_final_snr。
            match eval_scalar(
                "norm_final_snr",
                &[atlas_formula::Value::Scalar(final_v), atlas_formula::Value::Scalar(c2f2)],
            ) {
                Ok(snr) => recurrence.snr = Some(snr),
                Err(error) => reasons.push(error.reason().to_string()),
            }
        }
    }

    // 爆炸深度：v_max 是输入，缺失 ⇒ missing（不是默认值）
    if let Some(v_max) = declaration.v_max {
        if let Some(c2f2) = last_c2f2 {
            match explosion_depth(v0, c2f2, v_max) {
                Ok(depth) => recurrence.explosion_depth = Some(depth),
                Err(error) => reasons.push(error.reason().to_string()),
            }
        }
    } else {
        reasons.push("v_max_absent: 爆炸阈值上限未声明 ⇒ explosion_depth 不产出".into());
    }

    // 尺度不变性：rescale 时的偏差界 D_ε = |1 − sqrt((s²+ε)/(g²s²+ε))|
    if rescale {
        if let Some(gamma) = declaration.gamma {
            if gamma <= 0.0 {
                reasons.push(format!("gamma_invalid: γ={gamma} ≤ 0 ⇒ 尺度偏差界无定义"));
            } else {
                let s2 = 1.0; // 归一化后 s² 的基准；显式向量情形由调用方给 x
                // 数学定义唯一来源是公式 norm_scale_deviation_bound，不在此手写 sqrt/abs。
                match eval_scalar(
                    "norm_scale_deviation_bound",
                    &[
                        atlas_formula::Value::Scalar(gamma),
                        atlas_formula::Value::Scalar(s2),
                        atlas_formula::Value::Scalar(declaration.epsilon),
                    ],
                ) {
                    Ok(bound) => recurrence.scale_invariance_bound = Some(bound),
                    Err(error) => reasons.push(error.reason().to_string()),
                }
            }
        }
    }

    if !reasons.is_empty() {
        recurrence.status = "undetermined".into();
        recurrence.reasons = reasons;
    }
    Ok(recurrence)
}

#[cfg(test)]
mod tests;
