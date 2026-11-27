//! 深度分离定理的定量形式（K 系列 K75 裁决接入）。
//!
//! K75 的裁决是 `schema`：对象是「给定显式深度与宽度，深度分离的定量优势能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 深度分离的指数优势 `exp(d)` vs 多项式宽度（Eldan–Shamir 型）是标准结果；**具体函数的构造未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_DEPTHSEP_REQUEST, SCHEMA_DEPTHSEP};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum DepthSepError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl DepthSepError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { DepthSepError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { DepthSepError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { DepthSepError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            DepthSepError::Missing(r) | DepthSepError::Undetermined(r) | DepthSepError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.depthsep_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DepthSepRequest {
    /// 规模参数。
    pub n: u32,

    /// 深度。
    pub depth: u32,

    /// 宽度。
    pub width: u32,
}

/// 读数（产物 `atlas.depthsep/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DepthSep {
    /// 产物 schema 标识。
    pub schema: String,
    /// 深度分离优势（leading 阶）。
    pub advantage: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 深度分离优势 `exp(depth)`：数学定义唯一来源是公式 `depthsep_advantage`，生产路径经求值器取值。
///
/// 溢出由求值器守住：结果非有限时如实报 undetermined，不把 Inf 当读数。
pub fn advantage(depth: u32) -> Result<f64, DepthSepError> {
    eval_scalar(
        "depthsep_advantage",
        &[atlas_formula::Value::Scalar(depth as f64)],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, DepthSepError> {
    atlas_compute::eval_scalar(name, args).map_err(DepthSepError::from)
}

impl From<atlas_compute::ExecFailure> for DepthSepError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        DepthSepError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &DepthSepRequest) -> Result<(), DepthSepError> {
    if request.n == 0 {
        return Err(DepthSepError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_depthsep(request: &DepthSepRequest) -> Result<DepthSep, DepthSepError> {
    validate(request)?;
    let reading = DepthSep {
        schema: SCHEMA_DEPTHSEP.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "depth_separation_quantitative",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "advantage": "depthsep_advantage",
            },
            "note": "显式深度/宽度上的分离优势；不构造函数",
        }),
        advantage: advantage(request.depth)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn depthsep_request_schema() -> &'static str { SCHEMA_DEPTHSEP_REQUEST }
