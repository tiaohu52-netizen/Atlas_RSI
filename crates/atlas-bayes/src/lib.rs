//! atlas-bayes —— 贝叶斯后验收缩率（K 系列 K86 裁决的接入）。
//!
//! K86 的裁决是 `schema`：对象是「给定显式样本量与先验/似然参数，贝叶斯后验收缩率能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 后验收缩率 `n^{−α/(2α+1)}`（α 为光滑性，Ghosal–van der Vaart 型）是标准结果；**具体先验的超参数未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod bayes;
pub mod schema;

pub use bayes::{
    BayesError, BayesRequest, Bayes, contraction_rate, evaluate_bayes, bayes_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_BAYES_REQUEST: &str = "atlas.bayes_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_BAYES: &str = "atlas.bayes/1";

#[cfg(test)]
mod tests;
