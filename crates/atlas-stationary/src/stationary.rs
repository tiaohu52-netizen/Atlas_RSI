//! 非凸优化的驻点界与加速收敛（K 系列 K87 裁决接入）。
//!
//! K87 的裁决是 `schema`：对象是「给定显式梯度精度与条件数，非凸优化的驻点界与加速收敛率能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 一阶驻点界 `O(1/ε²)`（非凸）与 Nesterov 加速 `O(1/ε)`（凸）是标准结果；**具体超参数未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_STATIONARY_REQUEST, SCHEMA_STATIONARY};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum StationaryError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl StationaryError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { StationaryError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { StationaryError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { StationaryError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            StationaryError::Missing(r) | StationaryError::Undetermined(r) | StationaryError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.stationary_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。`convex` 选择公式分支，是声明事实，保留。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StationaryRequest {
    /// 规模参数。
    pub n: u32,

    /// 梯度精度。
    pub epsilon: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 是否凸（缺省按非凸）。
    pub convex: Option<bool>,
}

/// 读数（产物 `atlas.stationary/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Stationary {
    /// 产物 schema 标识。
    pub schema: String,
    /// 驻点界。
    pub stationary_bound: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 驻点界：数学定义唯一来源是公式 `stationary_convex`（凸 `1/ε`）/ `stationary_nonconvex`（非凸 `1/ε²`），生产路径经求值器取值。
pub fn stationary_bound(epsilon: f64, convex: bool) -> Result<f64, StationaryError> {
    if !(epsilon > 0.0) || !epsilon.is_finite() {
        return Err(StationaryError::undetermined("epsilon_invalid: ε 必须为正有限"));
    }
    if convex {
        eval_scalar("stationary_convex", &[atlas_formula::Value::Scalar(epsilon)])
    } else {
        eval_scalar("stationary_nonconvex", &[atlas_formula::Value::Scalar(epsilon)])
    }
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, StationaryError> {
    atlas_compute::eval_scalar(name, args).map_err(StationaryError::from)
}

impl From<atlas_compute::ExecFailure> for StationaryError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        StationaryError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &StationaryRequest) -> Result<(), StationaryError> {
    if request.n == 0 {
        return Err(StationaryError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_stationary(request: &StationaryRequest) -> Result<Stationary, StationaryError> {
    validate(request)?;
    let convex = request.convex.unwrap_or(false);
    let formula_id = if convex { "stationary_convex" } else { "stationary_nonconvex" };
    let reading = Stationary {
        schema: SCHEMA_STATIONARY.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "nonconvex_stationary_bound",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "stationary_bound": formula_id,
            },
            "note": "显式 ε/L 上的驻点界；不执行优化",
        }),
        stationary_bound: stationary_bound(request.epsilon, convex)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn stationary_request_schema() -> &'static str { SCHEMA_STATIONARY_REQUEST }
