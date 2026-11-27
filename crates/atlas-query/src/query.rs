//! 通信复杂度与查询复杂度的下界（K 系列 K91 裁决接入）。
//!
//! K91 的裁决是 `schema`：对象是「给定显式输入规模与误差，通信复杂度与查询复杂度的下界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 索引问题的通信下界 `Ω(n)` 与二元搜索的查询复杂度 `⌈log₂n⌉` 是标准结果；**具体问题的下界依赖规约** ⇒ 只接受显式声明。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_QUERY_COMPLEXITY, SCHEMA_QUERY_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum QueryError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl QueryError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { QueryError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { QueryError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { QueryError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            QueryError::Missing(r) | QueryError::Undetermined(r) | QueryError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.query_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QueryRequest {
    /// 规模参数。
    pub n: u32,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 误差（缺省不报通信下界）。
    pub epsilon: Option<f64>,
}

/// 读数（产物 `atlas.query_complexity/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Query {
    /// 产物 schema 标识。
    pub schema: String,
    /// 二元搜索查询复杂度。
    pub binary_search_queries: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 通信下界（若给 ε）。
    pub communication_lower_bound: Option<f64>,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 二元搜索查询复杂度 `log₂n`：数学定义唯一来源是公式 `query_binary_search`，生产路径经求值器取值。
pub fn binary_search_queries(n: u32) -> Result<f64, QueryError> {
    if n < 2 {
        return Err(QueryError::undetermined("n_invalid: n 必须 ≥ 2"));
    }
    eval_scalar("query_binary_search", &[atlas_formula::Value::Scalar(n as f64)])
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, QueryError> {
    atlas_compute::eval_scalar(name, args).map_err(QueryError::from)
}

impl From<atlas_compute::ExecFailure> for QueryError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        QueryError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &QueryRequest) -> Result<(), QueryError> {
    if request.n == 0 {
        return Err(QueryError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_query(request: &QueryRequest) -> Result<Query, QueryError> {
    validate(request)?;
    let queries = binary_search_queries(request.n)?;
    let reading = Query {
        schema: SCHEMA_QUERY_COMPLEXITY.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "communication_and_query_lower_bounds",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "binary_search_queries": "query_binary_search",
            },
            "note": "显式 n/ε 上的下界；不执行协议",
        }),
        binary_search_queries: queries,
        // 通信下界目前是「给了 ε 就回显 n」的恒等回显，不是闭式计算：
        // 属 T7 降级/补真计算范围，本轮原样保留，不绑定公式、不发明算式。
        communication_lower_bound: request.epsilon.map(|_| request.n as f64),
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn query_request_schema() -> &'static str { SCHEMA_QUERY_REQUEST }
