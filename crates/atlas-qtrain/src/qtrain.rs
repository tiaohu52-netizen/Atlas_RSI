//! 量化训练的梯度偏差与误差传播（K 系列 K79 裁决接入）。
//!
//! K79 的裁决是 `schema`：对象是「给定显式量化步长与梯度方差，量化训练的梯度偏差与误差传播能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 量化梯度的偏差 `O(Δ²)` 与误差传播 `σ²·Δ²`（Δ 为步长）是标准结果；**具体量化器的 STE 常数未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_QTRAIN_REQUEST, SCHEMA_QTRAIN};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum QTrainError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl QTrainError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { QTrainError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { QTrainError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { QTrainError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            QTrainError::Missing(r) | QTrainError::Undetermined(r) | QTrainError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.qtrain_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QTrainRequest {
    /// 规模参数。
    pub n: u32,

    /// 量化步长。
    pub step: f64,

    /// 梯度方差。
    pub variance: f64,
}

/// 读数（产物 `atlas.qtrain/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QTrain {
    /// 产物 schema 标识。
    pub schema: String,
    /// 梯度偏差（leading 阶）。
    pub gradient_bias: f64,

    /// 误差传播。
    pub error_propagation: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 量化梯度偏差 `Δ²`：数学定义唯一来源是公式 `qtrain_bias`，生产路径经求值器取值。
pub fn gradient_bias(step: f64) -> Result<f64, QTrainError> {
    if !(step > 0.0) || !step.is_finite() {
        return Err(QTrainError::undetermined("step_invalid: 步长必须为正有限"));
    }
    eval_scalar("qtrain_bias", &[atlas_formula::Value::Scalar(step)])
}

/// 误差传播 `σ²·Δ²`：数学定义唯一来源是公式 `qtrain_propagation`，生产路径经求值器取值。
pub fn error_propagation(variance: f64, step: f64) -> Result<f64, QTrainError> {
    if !(variance >= 0.0) || !variance.is_finite() {
        return Err(QTrainError::undetermined("variance_invalid: 方差必须非负有限"));
    }
    eval_scalar(
        "qtrain_propagation",
        &[
            atlas_formula::Value::Scalar(variance),
            atlas_formula::Value::Scalar(step),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, QTrainError> {
    atlas_compute::eval_scalar(name, args).map_err(QTrainError::from)
}

impl From<atlas_compute::ExecFailure> for QTrainError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        QTrainError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &QTrainRequest) -> Result<(), QTrainError> {
    if request.n == 0 {
        return Err(QTrainError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_qtrain(request: &QTrainRequest) -> Result<QTrain, QTrainError> {
    validate(request)?;
    let bias = gradient_bias(request.step)?;
    let propagation = error_propagation(request.variance, request.step)?;
    let reading = QTrain {
        schema: SCHEMA_QTRAIN.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "quantized_training_gradient_bias",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "gradient_bias": "qtrain_bias",
                "error_propagation": "qtrain_propagation",
            },
            "note": "显式 Δ/σ² 上的梯度偏差；不执行量化训练",
        }),
        gradient_bias: bias,
        error_propagation: propagation,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn qtrain_request_schema() -> &'static str { SCHEMA_QTRAIN_REQUEST }
