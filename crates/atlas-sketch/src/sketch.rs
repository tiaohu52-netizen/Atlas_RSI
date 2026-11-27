//! 随机降维的复杂度（K 系列 K41 裁决接入）。
//!
//! K41 的裁决是 `边`：对象是「给定显式点数 `n`、失真 `ε`、失败概率 `δ` 与目标秩/过采样，
//! JL 引理的目标维数、随机 SVD 的样本量与失败概率—维数关系能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的 `n`、`ε`、`δ`、目标秩 `k` 与过采样 `p`。本模块不读
//! safetensors/GGUF payload，不加载任何模型，不执行任何采样或矩阵分解。
//!
//! # 诚实边界
//!
//! JL 目标维数 `d = ⌈4·ln(n)/(ε²/2 − ε³/3)⌉`（Achlioptas 常数 4）与失败概率—维数关系
//! `d_δ = ⌈4·ln(n/δ)/(ε²/2 − ε³/3)⌉` 是标准 JL 引理；随机 SVD 样本量 `k + p`。
//! `ε ≤ 0` 或 `ε ≥ 1` 或 `n ≤ 1` ⇒ `undetermined`；`δ` 不在 `(0,1)` ⇒ `undetermined`；
//! 缺字段 ⇒ `missing`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_SKETCH_COMPLEXITY, SCHEMA_SKETCH_COMPLEXITY_REQUEST};

/// Achlioptas JL 引理的分子常数 4。
pub const ACHLIOPTAS_NUMERATOR: f64 = 4.0;

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum SketchComplexityError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1 payload 侧的真实矩阵。
    NeedsBackend(String),
}

impl SketchComplexityError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        SketchComplexityError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        SketchComplexityError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        SketchComplexityError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            SketchComplexityError::Missing(reason)
            | SketchComplexityError::Undetermined(reason)
            | SketchComplexityError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.sketch_complexity_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SketchComplexityRequest {
    /// 点数 `n`（必须 > 1）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    /// 失真参数 `ε`（必须满足 `0 < ε < 1`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsilon: Option<f64>,
    /// 失败概率 `δ`（必须满足 `0 < δ < 1`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// 目标秩 `k`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k: Option<u32>,
    /// 过采样量 `p`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p: Option<u32>,
}

/// 读数（产物 `atlas.sketch_complexity/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SketchComplexity {
    /// 产物 schema 标识。
    pub schema: String,
    /// 点数。
    pub n: u32,
    /// 失真参数。
    pub epsilon: f64,
    /// 失败概率。
    pub delta: f64,
    /// 目标秩。
    pub k: u32,
    /// 过采样量。
    pub p: u32,
    /// JL 分母 `ε²/2 − ε³/3`。
    pub denominator: f64,
    /// JL 目标维数 `⌈4·ln(n)/(ε²/2 − ε³/3)⌉`。
    pub jl_dimension: u32,
    /// 失败概率 `δ` 对应的目标维数 `⌈4·ln(n/δ)/(ε²/2 − ε³/3)⌉`。
    pub jl_dimension_for_delta: u32,
    /// 随机 SVD 样本量 `k + p`。
    pub random_svd_samples: u64,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// JL 分母 `ε²/2 − ε³/3`（要求 `0 < ε < 1`）。
pub fn jl_denominator(epsilon: f64) -> Result<f64, SketchComplexityError> {
    if !epsilon.is_finite() || epsilon <= 0.0 || epsilon >= 1.0 {
        return Err(SketchComplexityError::undetermined(format!(
            "epsilon_invalid: JL 界要求 0 < ε < 1，收到 {epsilon}"
        )));
    }
    Ok(epsilon * epsilon / 2.0 - epsilon * epsilon * epsilon / 3.0)
}

/// JL 目标维数 `⌈4·ln(n)/(ε²/2 − ε³/3)⌉`（Achlioptas 常数 4）。
pub fn jl_dimension(n: u32, epsilon: f64) -> Result<u32, SketchComplexityError> {
    if n <= 1 {
        return Err(SketchComplexityError::undetermined(
            "n_invalid: JL 界要求 n > 1",
        ));
    }
    let denominator = jl_denominator(epsilon)?;
    let dimension = (ACHLIOPTAS_NUMERATOR * (n as f64).ln() / denominator).ceil();
    Ok(dimension as u32)
}

/// 失败概率 `δ` 对应的目标维数 `⌈4·ln(n/δ)/(ε²/2 − ε³/3)⌉`。
pub fn jl_dimension_for_delta(
    n: u32,
    epsilon: f64,
    delta: f64,
) -> Result<u32, SketchComplexityError> {
    if n <= 1 {
        return Err(SketchComplexityError::undetermined(
            "n_invalid: JL 界要求 n > 1",
        ));
    }
    let denominator = jl_denominator(epsilon)?;
    if !delta.is_finite() || delta <= 0.0 || delta >= 1.0 {
        return Err(SketchComplexityError::undetermined(format!(
            "delta_invalid: 失败概率 δ 必须满足 0 < δ < 1，收到 {delta}"
        )));
    }
    let dimension = (ACHLIOPTAS_NUMERATOR * (n as f64 / delta).ln() / denominator).ceil();
    Ok(dimension as u32)
}

/// 随机 SVD 样本量 `k + p`。
pub fn random_svd_samples(k: u32, p: u32) -> u64 {
    k as u64 + p as u64
}

/// 由请求产出草图复杂度读数。
pub fn evaluate_sketch_complexity(
    request: &SketchComplexityRequest,
) -> Result<SketchComplexity, SketchComplexityError> {
    let n = request
        .n
        .ok_or_else(|| SketchComplexityError::missing("n_missing: 未提供点数"))?;
    let epsilon = request
        .epsilon
        .ok_or_else(|| SketchComplexityError::missing("epsilon_missing: 未提供失真参数"))?;
    let delta = request
        .delta
        .ok_or_else(|| SketchComplexityError::missing("delta_missing: 未提供失败概率"))?;
    let k = request
        .k
        .ok_or_else(|| SketchComplexityError::missing("k_missing: 未提供目标秩"))?;
    let p = request
        .p
        .ok_or_else(|| SketchComplexityError::missing("p_missing: 未提供过采样量"))?;
    if n <= 1 {
        return Err(SketchComplexityError::undetermined(
            "n_invalid: JL 界要求 n > 1",
        ));
    }
    let denominator = jl_denominator(epsilon)?;
    if !delta.is_finite() || delta <= 0.0 || delta >= 1.0 {
        return Err(SketchComplexityError::undetermined(format!(
            "delta_invalid: 失败概率 δ 必须满足 0 < δ < 1，收到 {delta}"
        )));
    }
    let dimension = jl_dimension(n, epsilon)?;
    let dimension_for_delta = jl_dimension_for_delta(n, epsilon, delta)?;
    Ok(SketchComplexity {
        schema: SCHEMA_SKETCH_COMPLEXITY.into(),
        n,
        epsilon,
        delta,
        k,
        p,
        denominator,
        jl_dimension: dimension,
        jl_dimension_for_delta: dimension_for_delta,
        random_svd_samples: random_svd_samples(k, p),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "sketch_complexity",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "note": "显式 n/ε/δ/k/p 上的 JL 维数与随机 SVD 样本量；不执行采样/分解",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn sketch_request_schema() -> &'static str {
    SCHEMA_SKETCH_COMPLEXITY_REQUEST
}
