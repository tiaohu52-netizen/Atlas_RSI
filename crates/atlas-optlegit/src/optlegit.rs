//! 编译器优化的合法性：依赖与别名分析（K 系列 K56 裁决接入）。
//!
//! K56 的裁决是 `边`：对象是「给定显式依赖图与候选交换/重排，优化是否保持语义能否闭式判定」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 依赖图的传递闭包与别名不相交判据是标准结果；**指针别名分析的一般情形不可判定** ⇒ 只接受显式依赖声明。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_OPTLEGIT_REQUEST, SCHEMA_OPTLEGIT};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum OptLegitError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl OptLegitError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { OptLegitError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { OptLegitError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { OptLegitError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            OptLegitError::Missing(r) | OptLegitError::Undetermined(r) | OptLegitError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.optlegit_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OptLegitRequest {
    /// 规模参数。
    pub n: u32,

    /// 依赖边数。
    pub edges: u32,

    /// 是否无别名。
    pub alias_free: bool,
}

/// 读数（产物 `atlas.optlegit/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OptLegit {
    /// 产物 schema 标识。
    pub schema: String,
    /// 依赖路径长度。
    pub dependence_length: f64,

    /// 重排是否合法。
    pub reorder_legal: bool,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 依赖路径长度。
///
/// 现状是**恒等回显**（`edges` 原样转 f64），不是依赖图上的路径计算：
/// 属 T7 降级/补真计算范围，本轮原样保留，不迁公式、不发明算式。
pub fn dependence_length(edges: u32) -> f64 { edges as f64 }
fn validate(request: &OptLegitRequest) -> Result<(), OptLegitError> {
    if request.n == 0 {
        return Err(OptLegitError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_optlegit(request: &OptLegitRequest) -> Result<OptLegit, OptLegitError> {
    validate(request)?;
    let reading = OptLegit {
        schema: SCHEMA_OPTLEGIT.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "optimization_legality",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "note": "显式依赖图上的优化合法性；不执行优化",
        }),
        dependence_length: dependence_length(request.edges),
        // 声明回显：重排合法性直接来自调用方的无别名声明，不是判定计算（T7 范围）。
        reorder_legal: request.alias_free,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn optlegit_request_schema() -> &'static str { SCHEMA_OPTLEGIT_REQUEST }
