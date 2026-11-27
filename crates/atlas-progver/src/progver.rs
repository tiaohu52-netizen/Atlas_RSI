//! 程序验证与程序逻辑（Hoare/分离逻辑/WP）（K 系列 K54 裁决接入）。
//!
//! K54 的裁决是 `边`：对象是「给定显式前置/后置条件与语句序列，Hoare 三元组与最弱前置条件能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! Hoare 逻辑的组合规则与 WP 的递归定义是标准结果；**一阶可证明性的判定需要定理证明器** ⇒ `undetermined`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_PROGVER_REQUEST, SCHEMA_PROGVER};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum ProgVerError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl ProgVerError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { ProgVerError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { ProgVerError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { ProgVerError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            ProgVerError::Missing(r) | ProgVerError::Undetermined(r) | ProgVerError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.progver_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProgVerRequest {
    /// 规模参数。
    pub n: u32,

    /// 语句数。
    pub statements: u32,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 前置条件强度（缺省不报）。
    pub precondition_strength: Option<f64>,
}

/// 读数（产物 `atlas.progver/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProgVer {
    /// 产物 schema 标识。
    pub schema: String,
    /// WP 递归深度。
    pub wp_depth: f64,

    /// Hoare 组合规则是否适用。
    pub hoare_composable: bool,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// WP 递归深度。
///
/// 现状是**恒等回显**（`statements` 原样转 f64），不是 WP 递归计算：
/// 属 T7 降级/补真计算范围，本轮原样保留，不迁公式、不发明算式。
pub fn wp_depth(statements: u32) -> f64 { statements as f64 }
fn validate(request: &ProgVerRequest) -> Result<(), ProgVerError> {
    if request.n == 0 {
        return Err(ProgVerError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_progver(request: &ProgVerRequest) -> Result<ProgVer, ProgVerError> {
    validate(request)?;
    let reading = ProgVer {
        schema: SCHEMA_PROGVER.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "hoare_and_weakest_precondition",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "note": "显式语句数与 WP 递归深度上的验证读数；不执行定理证明",
        }),
        wp_depth: wp_depth(request.statements),
        // 常量回显：Hoare 可组合性恒为 true，不是判定计算（T7 范围）。
        hoare_composable: true,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn progver_request_schema() -> &'static str { SCHEMA_PROGVER_REQUEST }
