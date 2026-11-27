//! 程序变换与重写：合流与终止（K 系列 K57 裁决接入）。
//!
//! K57 的裁决是 `schema`：对象是「给定显式重写规则数与项大小，合流性与终止性的判据能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! Newman 引理（局部合流 + 终止 ⇒ 合流）与多项式解释的终止性判据是标准结果；**一般项重写的合流性判定不可判定** ⇒ 只接受显式判据。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_REWRITE_REQUEST, SCHEMA_REWRITE};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum RewriteError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl RewriteError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { RewriteError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { RewriteError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { RewriteError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            RewriteError::Missing(r) | RewriteError::Undetermined(r) | RewriteError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.rewrite_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。`terminating` 是 Newman 引理的前提声明，保留。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RewriteRequest {
    /// 规模参数。
    pub n: u32,

    /// 重写规则数。
    pub rules: u32,

    /// 是否终止。
    pub terminating: bool,
}

/// 读数（产物 `atlas.rewrite/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Rewrite {
    /// 产物 schema 标识。
    pub schema: String,
    /// 临界对数上界。
    pub critical_pairs_bound: f64,

    /// 局部合流判定。
    pub locally_confluent: String,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 临界对数上界 `rules²`：数学定义唯一来源是公式 `rewrite_critical_pairs`，生产路径经求值器取值。
pub fn critical_pairs_bound(rules: u32) -> Result<f64, RewriteError> {
    eval_scalar(
        "rewrite_critical_pairs",
        &[atlas_formula::Value::Scalar(rules as f64)],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, RewriteError> {
    atlas_compute::eval_scalar(name, args).map_err(RewriteError::from)
}

impl From<atlas_compute::ExecFailure> for RewriteError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        RewriteError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &RewriteRequest) -> Result<(), RewriteError> {
    if request.n == 0 {
        return Err(RewriteError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_rewrite(request: &RewriteRequest) -> Result<Rewrite, RewriteError> {
    validate(request)?;
    let reading = Rewrite {
        schema: SCHEMA_REWRITE.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "confluence_and_termination",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "critical_pairs_bound": "rewrite_critical_pairs",
            },
            "note": "显式规则数/项大小上的合流判据；不执行重写",
        }),
        critical_pairs_bound: critical_pairs_bound(request.rules)?,
        locally_confluent: "needs_critical_pairs".into(),
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn rewrite_request_schema() -> &'static str { SCHEMA_REWRITE_REQUEST }
