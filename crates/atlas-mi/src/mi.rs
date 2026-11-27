//! 互信息估计与熵率的可算化（K 系列 K95 裁决接入）。
//!
//! K95 的裁决是 `schema`：对象是「给定显式直方图与样本数，互信息/熵率的估计误差能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! Miller–Madow 偏差 `O(|X||Y|/n)` 与熵的插件估计偏差是标准结果；**连续变量的密度估计未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_MI_REQUEST, SCHEMA_MI};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum MiError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl MiError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { MiError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { MiError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { MiError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            MiError::Missing(r) | MiError::Undetermined(r) | MiError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.mi_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MiRequest {
    /// 规模参数。
    pub n: u32,

    /// X 分箱数。
    pub x_bins: u32,

    /// Y 分箱数。
    pub y_bins: u32,

    /// 样本数。
    pub samples: u32,
}

/// 读数（产物 `atlas.mi/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Mi {
    /// 产物 schema 标识。
    pub schema: String,
    /// Miller–Madow 偏差（leading 阶）。
    pub miller_madow_bias: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// Miller–Madow 偏差 `|X||Y|/n`：数学定义唯一来源是公式 `mi_miller_madow`，生产路径经求值器取值。
pub fn miller_madow_bias(x_bins: u32, y_bins: u32, samples: u32) -> Result<f64, MiError> {
    if samples == 0 {
        return Err(MiError::undetermined("samples_zero: 样本数必须 ≥ 1"));
    }
    eval_scalar(
        "mi_miller_madow",
        &[
            atlas_formula::Value::Scalar(x_bins as f64),
            atlas_formula::Value::Scalar(y_bins as f64),
            atlas_formula::Value::Scalar(samples as f64),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, MiError> {
    atlas_compute::eval_scalar(name, args).map_err(MiError::from)
}

impl From<atlas_compute::ExecFailure> for MiError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        MiError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &MiRequest) -> Result<(), MiError> {
    if request.n == 0 {
        return Err(MiError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_mi(request: &MiRequest) -> Result<Mi, MiError> {
    validate(request)?;
    let reading = Mi {
        schema: SCHEMA_MI.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "mutual_information_entropy_rate",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "miller_madow_bias": "mi_miller_madow",
            },
            "note": "显式直方图/样本数上的估计误差；不执行估计",
        }),
        miller_madow_bias: miller_madow_bias(request.x_bins, request.y_bins, request.samples)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn mi_request_schema() -> &'static str { SCHEMA_MI_REQUEST }
