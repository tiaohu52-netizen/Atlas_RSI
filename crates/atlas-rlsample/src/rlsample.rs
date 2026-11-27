//! 强化学习的样本复杂度（K 系列 K85 裁决接入）。
//!
//! K85 的裁决是 `schema`：对象是「给定显式状态/动作数与 horizon，强化学习的样本复杂度能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! tabular MDP 的样本复杂度 `O(SA·H/ε²)`（Azar–Munos–Kakade 型）是标准结果；**函数逼近情形未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_RLSAMPLE_REQUEST, SCHEMA_RLSAMPLE};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum RlSampleError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl RlSampleError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { RlSampleError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { RlSampleError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { RlSampleError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            RlSampleError::Missing(r) | RlSampleError::Undetermined(r) | RlSampleError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.rlsample_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RlSampleRequest {
    /// 规模参数。
    pub n: u32,

    /// 状态数。
    pub states: u32,

    /// 动作数。
    pub actions: u32,

    /// horizon。
    pub horizon: u32,

    /// 精度。
    pub epsilon: f64,
}

/// 读数（产物 `atlas.rlsample/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RlSample {
    /// 产物 schema 标识。
    pub schema: String,
    /// 样本复杂度（leading 阶）。
    pub sample_complexity: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 样本复杂度 `S·A·H/ε²`：数学定义唯一来源是公式 `rlsample_complexity`，生产路径经求值器取值。
pub fn sample_complexity(states: u32, actions: u32, horizon: u32, epsilon: f64) -> Result<f64, RlSampleError> {
    if states == 0 || actions == 0 || horizon == 0 {
        return Err(RlSampleError::undetermined("dimension_zero: S/A/H 必须 ≥ 1"));
    }
    if !(epsilon > 0.0) || !epsilon.is_finite() {
        return Err(RlSampleError::undetermined("epsilon_invalid: ε 必须为正有限"));
    }
    eval_scalar(
        "rlsample_complexity",
        &[
            atlas_formula::Value::Scalar(states as f64),
            atlas_formula::Value::Scalar(actions as f64),
            atlas_formula::Value::Scalar(horizon as f64),
            atlas_formula::Value::Scalar(epsilon),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, RlSampleError> {
    atlas_compute::eval_scalar(name, args).map_err(RlSampleError::from)
}

impl From<atlas_compute::ExecFailure> for RlSampleError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        RlSampleError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &RlSampleRequest) -> Result<(), RlSampleError> {
    if request.n == 0 {
        return Err(RlSampleError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_rlsample(request: &RlSampleRequest) -> Result<RlSample, RlSampleError> {
    validate(request)?;
    let reading = RlSample {
        schema: SCHEMA_RLSAMPLE.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "rl_sample_complexity",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "sample_complexity": "rlsample_complexity",
            },
            "note": "显式 S/A/H/ε 上的样本复杂度；不训练",
        }),
        sample_complexity: sample_complexity(request.states, request.actions, request.horizon, request.epsilon)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn rlsample_request_schema() -> &'static str { SCHEMA_RLSAMPLE_REQUEST }
