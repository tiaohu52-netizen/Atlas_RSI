//! atlas-rewrite —— 程序变换与重写：合流与终止（K 系列 K57 裁决的接入）。
//!
//! K57 的裁决是 `schema`：对象是「给定显式重写规则数与项大小，合流性与终止性的判据能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Newman 引理（局部合流 + 终止 ⇒ 合流）与多项式解释的终止性判据是标准结果；**一般项重写的合流性判定不可判定** ⇒ 只接受显式判据。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod rewrite;
pub mod schema;

pub use rewrite::{
    RewriteError, RewriteRequest, Rewrite, critical_pairs_bound, evaluate_rewrite,
    rewrite_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_REWRITE_REQUEST: &str = "atlas.rewrite_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_REWRITE: &str = "atlas.rewrite/1";

#[cfg(test)]
mod tests;
