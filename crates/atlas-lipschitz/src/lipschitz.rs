//! Transformer 的 Lipschitz 常数与算子范数（K 系列 K74 裁决接入）。
//!
//! K74 的裁决是 `schema`：对象是「给定显式层谱范数与注意力温度，Transformer 的 Lipschitz 常数能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! Lipschitz 常数的层间乘积上界 `∏‖W_i‖` 与注意力温度的缩放是标准结果；**具体数据相关的 Lipschitz 常数未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_LIPSCHITZ_REQUEST, SCHEMA_LIPSCHITZ};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum LipschitzError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl LipschitzError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { LipschitzError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { LipschitzError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { LipschitzError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            LipschitzError::Missing(r) | LipschitzError::Undetermined(r) | LipschitzError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.lipschitz_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LipschitzRequest {
    /// 规模参数。
    pub n: u32,

    /// 各层算子范数之积。
    pub layer_norms: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 注意力温度（缺省不报缩放）。
    pub temperature: Option<f64>,
}

/// 读数（产物 `atlas.lipschitz/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Lipschitz {
    /// 产物 schema 标识。
    pub schema: String,
    /// Lipschitz 常数上界。
    pub lipschitz_bound: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 温度缩放因子（若给温度）。
    pub temperature_scaling: Option<f64>,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// Lipschitz 上界 `∏‖W_i‖`：数学定义唯一来源是公式 `lipschitz_product`，生产路径经求值器取值。
///
/// 层范数之积由请求显式声明（逐层谱范数需要权重 payload ⇒ 不在本模块计算）。
pub fn lipschitz_bound(layer_norms: f64) -> Result<f64, LipschitzError> {
    if !(layer_norms >= 1.0) || !layer_norms.is_finite() {
        return Err(LipschitzError::undetermined("norm_invalid: 层范数之积必须 ≥ 1"));
    }
    eval_scalar(
        "lipschitz_product",
        &[atlas_formula::Value::Scalar(layer_norms)],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, LipschitzError> {
    atlas_compute::eval_scalar(name, args).map_err(LipschitzError::from)
}

impl From<atlas_compute::ExecFailure> for LipschitzError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        LipschitzError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &LipschitzRequest) -> Result<(), LipschitzError> {
    if request.n == 0 {
        return Err(LipschitzError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_lipschitz(request: &LipschitzRequest) -> Result<Lipschitz, LipschitzError> {
    validate(request)?;
    let reading = Lipschitz {
        schema: SCHEMA_LIPSCHITZ.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "transformer_lipschitz",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "lipschitz_bound": "lipschitz_product",
            },
            "note": "显式层范数上的 Lipschitz 上界；不构造模型",
        }),
        lipschitz_bound: lipschitz_bound(request.layer_norms)?,
        temperature_scaling: request.temperature,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn lipschitz_request_schema() -> &'static str { SCHEMA_LIPSCHITZ_REQUEST }
