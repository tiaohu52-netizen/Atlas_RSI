//! atlas-bisim —— 程序语义等价与互模拟（K 系列 K58 裁决的接入）。
//!
//! K58 的裁决是 `schema`：对象是「给定显式迁移系统与标签集，互模拟等价与迹等价的判据能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 互模拟等价的划分精化复杂度 `O(m·log n)` 与迹等价 ⊇ 互模拟是标准结果；**无限状态系统的互模拟判定不可判定** ⇒ 只接受有限声明。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod bisim;
pub mod schema;

pub use bisim::{
    BisimError, BisimRequest, Bisim, refinement_complexity, evaluate_bisim, bisim_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_BISIM_REQUEST: &str = "atlas.bisim_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_BISIM: &str = "atlas.bisim/1";

#[cfg(test)]
mod tests;
