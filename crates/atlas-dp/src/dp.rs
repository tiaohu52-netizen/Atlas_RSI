//! 差分隐私的预算合成算术（K 系列 K88 裁决接入）。
//!
//! K88 的裁决是 `边`：对象是「给定显式每步隐私预算与组合数，差分隐私的合成预算能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 基本组合 `ε_total = k·ε`（线性合成）与高级组合 `O(√(k·log(1/δ))·ε + k·ε·e^ε)`（Dwork–Rothblum–Vadhan）是标准结果；**具体机制的噪声校准未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_DP_REQUEST, SCHEMA_DP};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum DpError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl DpError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { DpError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { DpError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { DpError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            DpError::Missing(r) | DpError::Undetermined(r) | DpError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.dp_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DpRequest {
    /// 规模参数。
    pub n: u32,

    /// 组合步数。
    pub steps: u32,

    /// 单步隐私预算。
    pub epsilon: f64,

    /// 松弛参数。
    pub delta: f64,
}

/// 读数（产物 `atlas.dp/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Dp {
    /// 产物 schema 标识。
    pub schema: String,
    /// 线性合成预算。
    pub basic_composition: f64,

    /// 高级合成预算（leading 阶）。
    pub advanced_composition: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, DpError> {
    atlas_compute::eval_scalar(name, args).map_err(DpError::from)
}

impl From<atlas_compute::ExecFailure> for DpError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        DpError::Undetermined(failure.reason().to_string())
    }
}

/// 线性合成 `k·ε`：数学定义唯一来源是公式 `dp_basic_composition`，生产路径经求值器取值。
pub fn basic_composition(steps: u32, epsilon: f64) -> Result<f64, DpError> {
    if !(epsilon >= 0.0) || !epsilon.is_finite() {
        return Err(DpError::undetermined("epsilon_invalid: ε 必须非负有限"));
    }
    eval_scalar(
        "dp_basic_composition",
        &[
            atlas_formula::Value::Scalar(steps as f64),
            atlas_formula::Value::Scalar(epsilon),
        ],
    )
}

/// 高级合成 leading 阶 `√(k·log(1/δ))·ε`：数学定义唯一来源是公式 `dp_advanced_composition`。
pub fn advanced_composition(steps: u32, epsilon: f64, delta: f64) -> Result<f64, DpError> {
    if !(delta > 0.0) || !(delta < 1.0) || !delta.is_finite() {
        return Err(DpError::undetermined("delta_invalid: δ 必须在 (0,1)"));
    }
    eval_scalar(
        "dp_advanced_composition",
        &[
            atlas_formula::Value::Scalar(steps as f64),
            atlas_formula::Value::Scalar(epsilon),
            atlas_formula::Value::Scalar(delta),
        ],
    )
}
fn validate(request: &DpRequest) -> Result<(), DpError> {
    if request.n == 0 {
        return Err(DpError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_dp(request: &DpRequest) -> Result<Dp, DpError> {
    validate(request)?;
    let reading = Dp {
        schema: SCHEMA_DP.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "dp_budget_composition",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "basic_composition": "dp_basic_composition",
                "advanced_composition": "dp_advanced_composition",
            },
            "note": "显式 k/ε/δ 上的合成预算；不执行机制",
        }),
        basic_composition: basic_composition(request.steps, request.epsilon)?,
        advanced_composition: advanced_composition(request.steps, request.epsilon, request.delta)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn dp_request_schema() -> &'static str { SCHEMA_DP_REQUEST }
