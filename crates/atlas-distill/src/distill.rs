//! 知识蒸馏的误差界（K 系列 K78 裁决接入）。
//!
//! K78 的裁决是 `schema`：对象是「给定显式教师/学生容量与温度，蒸馏的误差界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 蒸馏误差的教师逼近项 + 学生拟合项分解与温度缩放是标准结果；**具体架构的最优温度未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_DISTILL_REQUEST, SCHEMA_DISTILL};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum DistillError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl DistillError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { DistillError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { DistillError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { DistillError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            DistillError::Missing(r) | DistillError::Undetermined(r) | DistillError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.distill_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DistillRequest {
    /// 规模参数。
    pub n: u32,

    /// 教师逼近误差。
    pub teacher_error: f64,

    /// 学生拟合误差。
    pub student_error: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 温度（缺省不报缩放）。
    pub temperature: Option<f64>,
}

/// 读数（产物 `atlas.distill/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Distill {
    /// 产物 schema 标识。
    pub schema: String,
    /// 蒸馏总误差（分解）。
    pub total_error: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 温度缩放（若给温度）。
    pub temperature_scaling: Option<f64>,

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
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, DistillError> {
    atlas_compute::eval_scalar(name, args).map_err(DistillError::from)
}

impl From<atlas_compute::ExecFailure> for DistillError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        DistillError::Undetermined(failure.reason().to_string())
    }
}

/// 蒸馏误差分解 `教师误差 + 学生误差`：数学定义唯一来源是公式 `distill_error`，生产路径经求值器取值。
pub fn distill_error(teacher_error: f64, student_error: f64) -> Result<f64, DistillError> {
    if !(teacher_error >= 0.0) || !(student_error >= 0.0) || !teacher_error.is_finite() || !student_error.is_finite() {
        return Err(DistillError::undetermined("error_invalid: 误差必须非负有限"));
    }
    eval_scalar(
        "distill_error",
        &[
            atlas_formula::Value::Scalar(teacher_error),
            atlas_formula::Value::Scalar(student_error),
        ],
    )
}

/// 温度缩放 `1/T`：数学定义唯一来源是公式 `distill_temperature_scaling`；温度必须为正有限（T=0 发散 ⇒ undetermined）。
pub fn temperature_scaling(temperature: f64) -> Result<f64, DistillError> {
    if !(temperature > 0.0) || !temperature.is_finite() {
        return Err(DistillError::undetermined(format!(
            "temperature_invalid: T = {temperature} 必须为正有限"
        )));
    }
    eval_scalar("distill_temperature_scaling", &[atlas_formula::Value::Scalar(temperature)])
}
fn validate(request: &DistillRequest) -> Result<(), DistillError> {
    if request.n == 0 {
        return Err(DistillError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_distill(request: &DistillRequest) -> Result<Distill, DistillError> {
    validate(request)?;
    let temp_scaling = match request.temperature {
        Some(t) => Some(temperature_scaling(t)?),
        None => None,
    };
    let reading = Distill {
        schema: SCHEMA_DISTILL.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "distillation_error_bound",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "total_error": "distill_error",
                "temperature_scaling": "distill_temperature_scaling",
            },
            "note": "显式教师误差/学生误差/温度上的分解；不执行蒸馏",
        }),
        total_error: distill_error(request.teacher_error, request.student_error)?,
        temperature_scaling: temp_scaling,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn distill_request_schema() -> &'static str { SCHEMA_DISTILL_REQUEST }
