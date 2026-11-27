//! atlas-amortized —— 动态与摊还分析（K 系列 K47 裁决的接入）。
//!
//! K47 的裁决是 `schema`：对象是「给定显式操作序列与势函数参数，摊还代价与竞争比能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 势函数法的摊还代价 `Σc_i` 与聚合分析 `Σc_i/n` 是定义性闭量；**具体数据结构的最优势函数构造未登记** ⇒ 只接受显式操作代价。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod amortized;
pub mod schema;

pub use amortized::{
    AmortizedError, AmortizedRequest, Amortized, aggregate_amortized, evaluate_amortized,
    amortized_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_AMORTIZED_REQUEST: &str = "atlas.amortized_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_AMORTIZED: &str = "atlas.amortized/1";

#[cfg(test)]
mod tests;
