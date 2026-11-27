//! atlas-progver —— 程序验证与程序逻辑（Hoare/分离逻辑/WP）（K 系列 K54 裁决的接入）。
//!
//! K54 的裁决是 `边`：对象是「给定显式前置/后置条件与语句序列，Hoare 三元组与最弱前置条件能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Hoare 逻辑的组合规则与 WP 的递归定义是标准结果；**一阶可证明性的判定需要定理证明器** ⇒ `undetermined`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod progver;
pub mod schema;

pub use progver::{
    ProgVerError, ProgVerRequest, ProgVer, wp_depth, evaluate_progver, progver_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_PROGVER_REQUEST: &str = "atlas.progver_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_PROGVER: &str = "atlas.progver/1";

#[cfg(test)]
mod tests;
