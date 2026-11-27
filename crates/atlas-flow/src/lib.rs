//! atlas-flow —— Atlas 计算计划的严格校验层。
//!
//! 对应 `schemas/atlas.plan.schema.json`：节点是有类型端口的计算步骤，
//! 依赖构成 DAG。这里只做**校验与回执**，不执行任何模型代码。
//! 执行由 Python 侧负责；Rust 是计划能否进入执行的唯一权威。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod types;
mod validate;

/// 端口契约的 JSON Schema 生成（只有契约注册表需要，见 Cargo.toml 的 `schema`）。
#[cfg(feature = "schema")]
pub mod schema;

#[cfg(test)]
mod tests;

pub use types::*;
pub use validate::*;
