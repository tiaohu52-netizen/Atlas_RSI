//! atlas-query —— 通信复杂度与查询复杂度的下界（K 系列 K91 裁决的接入）。
//!
//! K91 的裁决是 `schema`：对象是「给定显式输入规模与误差，通信复杂度与查询复杂度的下界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 索引问题的通信下界 `Ω(n)` 与二元搜索的查询复杂度 `⌈log₂n⌉` 是标准结果；**具体问题的下界依赖规约** ⇒ 只接受显式声明。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod query;
pub mod schema;

pub use query::{
    QueryError, QueryRequest, Query, binary_search_queries, evaluate_query, query_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_QUERY_REQUEST: &str = "atlas.query_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_QUERY_COMPLEXITY: &str = "atlas.query_complexity/1";

#[cfg(test)]
mod tests;
