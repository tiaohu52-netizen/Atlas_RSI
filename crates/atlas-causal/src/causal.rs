//! 因果图的可辨识性与 do-演算（K 系列 K89 裁决接入）。
//!
//! K89 的裁决是 `schema`：对象是「给定显式 DAG 与干预变量，因果效应的可辨识性与 do-演算能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 后门准则与前门准则的可辨识性条件是标准结果；**具体图结构的可辨识性判定需要图遍历** ⇒ 只接受显式声明。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_CAUSAL_REQUEST, SCHEMA_CAUSAL};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum CausalError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl CausalError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { CausalError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { CausalError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { CausalError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            CausalError::Missing(r) | CausalError::Undetermined(r) | CausalError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.causal_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CausalRequest {
    /// 规模参数。
    pub n: u32,

    /// 调整集大小。
    pub parents: u32,

    /// 是否可辨识。
    pub identifiable: bool,
}

/// 读数（产物 `atlas.causal/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Causal {
    /// 产物 schema 标识。
    pub schema: String,
    /// 调整公式项数（leading 阶）。
    pub adjustment_terms: f64,

    /// 可辨识性判定。
    pub identifiable_verdict: bool,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 调整公式项数：数学定义唯一来源是公式 `causal_adjustment_terms`，生产路径经求值器取值。
pub fn adjustment_terms(parents: u32) -> Result<f64, CausalError> {
    eval_scalar("causal_adjustment_terms", &[atlas_formula::Value::Scalar(parents as f64)])
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, CausalError> {
    atlas_compute::eval_scalar(name, args).map_err(CausalError::from)
}

impl From<atlas_compute::ExecFailure> for CausalError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        CausalError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &CausalRequest) -> Result<(), CausalError> {
    if request.n == 0 {
        return Err(CausalError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_causal(request: &CausalRequest) -> Result<Causal, CausalError> {
    validate(request)?;
    let reading = Causal {
        schema: SCHEMA_CAUSAL.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "causal_identifiability",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "adjustment_terms": "causal_adjustment_terms",
            },
            "note": "显式图声明上的可辨识性；不执行推断",
        }),
        adjustment_terms: adjustment_terms(request.parents)?,
        identifiable_verdict: request.identifiable,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn causal_request_schema() -> &'static str { SCHEMA_CAUSAL_REQUEST }
