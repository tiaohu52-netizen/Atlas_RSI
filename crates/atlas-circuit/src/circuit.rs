//! Transformer 表达力的电路复杂度界（K 系列 K67 裁决接入）。
//!
//! K67 的裁决是 `schema`：对象是「给定显式深度/宽度与头数，Transformer 表达力的电路复杂度界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! Transformer 表达力的 TC⁰ 型上界与分离结果（Merrill–Sabharwal）是标准结果；**具体常数未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_CIRCUIT_REQUEST, SCHEMA_CIRCUIT};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum CircuitError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl CircuitError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { CircuitError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { CircuitError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { CircuitError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            CircuitError::Missing(r) | CircuitError::Undetermined(r) | CircuitError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.circuit_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CircuitRequest {
    /// 规模参数。
    pub n: u32,

    /// 层数。
    pub depth: u32,

    /// 宽度。
    pub width: u32,

    /// 头数。
    pub heads: u32,
}

/// 读数（产物 `atlas.circuit/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Circuit {
    /// 产物 schema 标识。
    pub schema: String,
    /// 电路规模上界（leading 阶）。
    pub circuit_size_bound: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 电路规模上界 `L·d²·h`：数学定义唯一来源是公式 `circuit_size`，生产路径经求值器取值。
pub fn circuit_size_bound(depth: u32, width: u32, heads: u32) -> Result<f64, CircuitError> {
    eval_scalar(
        "circuit_size",
        &[
            atlas_formula::Value::Scalar(depth as f64),
            atlas_formula::Value::Scalar(width as f64),
            atlas_formula::Value::Scalar(heads as f64),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, CircuitError> {
    atlas_compute::eval_scalar(name, args).map_err(CircuitError::from)
}

impl From<atlas_compute::ExecFailure> for CircuitError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        CircuitError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &CircuitRequest) -> Result<(), CircuitError> {
    if request.n == 0 {
        return Err(CircuitError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_circuit(request: &CircuitRequest) -> Result<Circuit, CircuitError> {
    validate(request)?;
    let reading = Circuit {
        schema: SCHEMA_CIRCUIT.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "transformer_circuit_complexity",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "circuit_size_bound": "circuit_size",
            },
            "note": "显式 d/h/L 上的电路复杂度界；不构造电路",
        }),
        circuit_size_bound: circuit_size_bound(request.depth, request.width, request.heads)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn circuit_request_schema() -> &'static str { SCHEMA_CIRCUIT_REQUEST }
