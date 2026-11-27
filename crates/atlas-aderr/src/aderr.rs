//! 自动微分的舍入误差算术（K 系列 K38 裁决接入）。
//!
//! K38 的裁决是 `边`：对象是「给定显式计算图的逐算子条件数、单位舍入与算子数，
//! 前向累积与反向累积的一阶舍入误差界能否闭式给出，并判定最优模式」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的逐算子条件数（`op_conditions`）、单位舍入 `u`、算子数 `n_ops`
//! 与反向累积因子 `reverse_factor`。本模块不读 safetensors/GGUF payload，不加载任何模型，
//! 不执行前向/反向，也不实现具体 AD 引擎。真实模型计算图与激活 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 前向累积一阶误差界 `u·Σκᵢ` 与反向累积一阶误差界 `u·Σκᵢ·f_rev` 是标准条件数型一阶界；
//! `reverse_factor` 必须由输入**显式声明**（缺失 ⇒ `missing`，不默认 1.0）。`n_ops = 0`、`u < 0`、
//! 条件数非有限、`op_conditions` 长度与 `n_ops` 不一致或反向因子非有限/为负 ⇒
//! `undetermined`；缺字段 ⇒ `missing`。与 **K29** `cost.adcost`（AD **代价**）划界：
//! 本模块是 AD **舍入误差**算术，不是代价。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_AD_ERROR, SCHEMA_AD_ERROR_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum AderrError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2/L4 的激活与梯度实测。
    NeedsBackend(String),
}

impl AderrError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        AderrError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        AderrError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        AderrError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            AderrError::Missing(reason)
            | AderrError::Undetermined(reason)
            | AderrError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.ad_error_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AderrRequest {
    /// 逐算子条件数 `κᵢ`（长度必须等于 `n_ops`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op_conditions: Option<Vec<f64>>,
    /// 单位舍入 `u`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub u: Option<f64>,
    /// 计算图里的初等算子数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_ops: Option<u32>,
    /// 反向累积因子 `f_rev`（必须显式声明；缺失 ⇒ `missing`，不默认 1.0）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reverse_factor: Option<f64>,
}

/// 读数（产物 `atlas.ad_error/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Aderr {
    /// 产物 schema 标识。
    pub schema: String,
    /// 算子数。
    pub n_ops: u32,
    /// 单位舍入。
    pub u: f64,
    /// 反向累积因子。
    pub reverse_factor: f64,
    /// 条件数之和 `Σκᵢ`。
    pub condition_sum: f64,
    /// 前向累积一阶误差界 `u·Σκᵢ`。
    pub forward_error_bound: f64,
    /// 反向累积一阶误差界 `u·Σκᵢ·f_rev`。
    pub reverse_error_bound: f64,
    /// 最优模式（误差界更小者：`forward` / `reverse`）。
    pub optimal_mode: String,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 前向累积一阶误差界 `u·Σκᵢ`。
pub fn forward_error_bound(u: f64, condition_sum: f64) -> f64 {
    u * condition_sum
}

/// 反向累积一阶误差界 `u·Σκᵢ·f_rev`。
pub fn reverse_error_bound(u: f64, condition_sum: f64, reverse_factor: f64) -> f64 {
    u * condition_sum * reverse_factor
}

/// 最优模式：误差界更小者；相等时取 `forward`。
pub fn optimal_mode(forward: f64, reverse: f64) -> &'static str {
    if reverse < forward {
        "reverse"
    } else {
        "forward"
    }
}

/// 校验请求并取出必填量。
fn validate(request: &AderrRequest) -> Result<(Vec<f64>, f64, u32, f64), AderrError> {
    let op_conditions = request
        .op_conditions
        .clone()
        .ok_or_else(|| AderrError::missing("op_conditions_missing: 未提供逐算子条件数"))?;
    let u = request
        .u
        .ok_or_else(|| AderrError::missing("u_missing: 未提供单位舍入"))?;
    let n_ops = request
        .n_ops
        .ok_or_else(|| AderrError::missing("n_ops_missing: 未提供算子数"))?;
    if n_ops == 0 {
        return Err(AderrError::undetermined(
            "n_ops_zero: 空图 ⇒ 误差界无定义",
        ));
    }
    if op_conditions.len() != n_ops as usize {
        return Err(AderrError::undetermined(format!(
            "op_count_mismatch: n_ops = {n_ops} 但 op_conditions 长度 = {}",
            op_conditions.len()
        )));
    }
    if !u.is_finite() || u < 0.0 {
        return Err(AderrError::undetermined(format!(
            "u_invalid: 单位舍入必须非负有限，收到 {u}"
        )));
    }
    for &condition in &op_conditions {
        if !condition.is_finite() {
            return Err(AderrError::undetermined(format!(
                "condition_non_finite: 条件数必须有限，收到 {condition}"
            )));
        }
        if condition < 0.0 {
            return Err(AderrError::undetermined(format!(
                "condition_negative: 条件数必须非负，收到 {condition}"
            )));
        }
    }
    let reverse_factor = request.reverse_factor.ok_or_else(|| {
        AderrError::missing("reverse_factor_missing: 反向累积因子 f_rev 必须显式声明（不默认 1.0）")
    })?;
    if !reverse_factor.is_finite() || reverse_factor < 0.0 {
        return Err(AderrError::undetermined(format!(
            "reverse_factor_invalid: 反向累积因子必须非负有限，收到 {reverse_factor}"
        )));
    }
    Ok((op_conditions, u, n_ops, reverse_factor))
}

/// 由请求产出 AD 舍入误差读数。
pub fn evaluate_aderr(request: &AderrRequest) -> Result<Aderr, AderrError> {
    let (op_conditions, u, n_ops, reverse_factor) = validate(request)?;
    let condition_sum: f64 = op_conditions.iter().sum();
    let forward = forward_error_bound(u, condition_sum);
    let reverse = reverse_error_bound(u, condition_sum, reverse_factor);
    Ok(Aderr {
        schema: SCHEMA_AD_ERROR.into(),
        n_ops,
        u,
        reverse_factor,
        condition_sum,
        forward_error_bound: forward,
        reverse_error_bound: reverse,
        optimal_mode: optimal_mode(forward, reverse).into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "ad_rounding_error",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "note": "显式条件数/舍入上的一阶 AD 舍入误差界；不执行前向/反向",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn aderr_request_schema() -> &'static str {
    SCHEMA_AD_ERROR_REQUEST
}
