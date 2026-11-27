//! 配置/格式语义与解析器歧义（K 系列 K62 裁决接入）。
//!
//! K62 的裁决是 `schema`：对象是「给定显式文法产生式与 token 数，解析树的歧义性与语法错误定位能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! LR(1) 的无歧义性与二义文法的判定是标准结果；**自然语言格式的歧义度量未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_FORMAT_REQUEST, SCHEMA_FORMAT};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum FormatError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl FormatError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { FormatError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { FormatError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { FormatError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            FormatError::Missing(r) | FormatError::Undetermined(r) | FormatError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.format_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FormatRequest {
    /// 规模参数。
    pub n: u32,

    /// 产生式数。
    pub productions: u32,

    /// 是否无歧义。
    pub unambiguous: bool,
}

/// 读数（产物 `atlas.format/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Format {
    /// 产物 schema 标识。
    pub schema: String,
    /// LR(1) 状态数上界。
    pub lr_states_bound: f64,

    /// 是否唯一可解析。
    pub parseable_uniquely: bool,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// LR(1) 状态数上界。
///
/// 现状是**恒等回显**（`productions` 原样转 f64），不是闭式计算：
/// 属 T7 降级/补真计算范围，本轮原样保留，不迁公式、不发明算式。
pub fn lr_states_bound(productions: u32) -> f64 { productions as f64 }
fn validate(request: &FormatRequest) -> Result<(), FormatError> {
    if request.n == 0 {
        return Err(FormatError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_format(request: &FormatRequest) -> Result<Format, FormatError> {
    validate(request)?;
    let reading = Format {
        schema: SCHEMA_FORMAT.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "format_and_parser_ambiguity",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "note": "显式文法规模上的解析判据；不构造解析器",
        }),
        lr_states_bound: lr_states_bound(request.productions),
        // 声明回显：唯一可解析性直接来自调用方声明，不是判定计算（T7 范围）。
        parseable_uniquely: request.unambiguous,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn format_request_schema() -> &'static str { SCHEMA_FORMAT_REQUEST }
