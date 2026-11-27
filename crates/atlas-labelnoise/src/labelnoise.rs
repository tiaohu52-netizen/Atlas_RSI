//! 数据质量与标签噪声的算术（K 系列 K96 裁决接入）。
//!
//! K96 的裁决是 `schema`：对象是「给定显式噪声率与样本量，标签噪声对经验风险的影响能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 对称标签噪声的风险偏移 `R_η = (1−η)·R + η·(1−R)` 与可纠（Tarintoni）条件是标准结果；**非对称噪声的识别未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_LABELNOISE_REQUEST, SCHEMA_LABELNOISE};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum LabelNoiseError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl LabelNoiseError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { LabelNoiseError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { LabelNoiseError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { LabelNoiseError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            LabelNoiseError::Missing(r) | LabelNoiseError::Undetermined(r) | LabelNoiseError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.labelnoise_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LabelNoiseRequest {
    /// 规模参数。
    pub n: u32,

    /// 噪声率。
    pub eta: f64,

    /// 干净风险。
    pub risk: f64,
}

/// 读数（产物 `atlas.labelnoise/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LabelNoise {
    /// 产物 schema 标识。
    pub schema: String,
    /// 噪声风险。
    pub noisy_risk: f64,

    /// 是否可纠（η < 0.5）。
    pub correctable: bool,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 噪声风险 `(1−η)·R + η·(1−R)`：数学定义唯一来源是公式 `labelnoise_risk`，生产路径经求值器取值。
pub fn noisy_risk(eta: f64, risk: f64) -> Result<f64, LabelNoiseError> {
    if !(0.0..=1.0).contains(&eta) || !(0.0..=1.0).contains(&risk) {
        return Err(LabelNoiseError::undetermined("rate_invalid: η 与 R 必须在 [0,1]"));
    }
    eval_scalar(
        "labelnoise_risk",
        &[
            atlas_formula::Value::Scalar(eta),
            atlas_formula::Value::Scalar(risk),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, LabelNoiseError> {
    atlas_compute::eval_scalar(name, args).map_err(LabelNoiseError::from)
}

impl From<atlas_compute::ExecFailure> for LabelNoiseError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        LabelNoiseError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &LabelNoiseRequest) -> Result<(), LabelNoiseError> {
    if request.n == 0 {
        return Err(LabelNoiseError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_labelnoise(request: &LabelNoiseRequest) -> Result<LabelNoise, LabelNoiseError> {
    validate(request)?;
    let noisy = noisy_risk(request.eta, request.risk)?;
    let reading = LabelNoise {
        schema: SCHEMA_LABELNOISE.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "label_noise_risk",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "noisy_risk": "labelnoise_risk",
            },
            "note": "显式 η/R 上的噪声风险；不训练",
        }),
        noisy_risk: noisy,
        correctable: request.eta < 0.5,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn labelnoise_request_schema() -> &'static str { SCHEMA_LABELNOISE_REQUEST }
