//! 类型系统与效应系统（K 系列 K53 裁决接入）。
//!
//! K53 的裁决是 `schema`：对象是「给定显式类型规则数与效应标注，类型推导的复杂度与效应传播的可靠性能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 类型推导的 `O(n·α(n))`（并查集型）与效应传播的可靠性是标准结果；**具体类型系统的可判定性边界未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_TYPESYS_REQUEST, SCHEMA_TYPESYS};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum TypeSysError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl TypeSysError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { TypeSysError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { TypeSysError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { TypeSysError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            TypeSysError::Missing(r) | TypeSysError::Undetermined(r) | TypeSysError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.typesys_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TypeSysRequest {
    /// 规模参数。
    pub n: u32,

    /// 类型规则数。
    pub rules: u32,
}

/// 读数（产物 `atlas.typesys/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TypeSys {
    /// 产物 schema 标识。
    pub schema: String,
    /// 推导复杂度（leading 阶）。
    pub derivation_complexity: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 推导复杂度（leading 阶）。
///
/// **恒等回显**：`O(n·α(n))` 的 leading 阶近似就是把声明的规则数原样读出，没有独立算术可迁
/// ——库内对应登记行本身就是恒等，经求值只会把同一个数再取一遍，故本 crate 显式声明不迁
/// （provenance 的 `declared_not_formula`），不从公式库取值。
pub fn derivation_complexity(rules: u32) -> f64 { rules as f64 }
fn validate(request: &TypeSysRequest) -> Result<(), TypeSysError> {
    if request.n == 0 {
        return Err(TypeSysError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_typesys(request: &TypeSysRequest) -> Result<TypeSys, TypeSysError> {
    validate(request)?;
    let reading = TypeSys {
        schema: SCHEMA_TYPESYS.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "type_derivation_and_effects",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "declared_not_formula": {
                "derivation_complexity": {
                    "kind": "independent_reference",
                    "subkind": "identity_echo",
                    "reason": "规则数原样回显；库内登记行是恒等 n，无独立算术可迁，不经公式求值",
                },
            },
            "note": "显式规则数上的推导复杂度 leading 阶；不执行类型推导。derivation_complexity 的恒等回显声明见 declared_not_formula",
        }),
        derivation_complexity: derivation_complexity(request.rules),
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn typesys_request_schema() -> &'static str { SCHEMA_TYPESYS_REQUEST }
