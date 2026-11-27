//! atlas-lpcomplex —— 线性规划的复杂度与条件数（K 系列 K16 裁决的接入）。
//!
//! K16 的裁决是 `schema`：对象是「给定显式 LP (c,A,b)，单纯形法/内点法的最坏复杂度、平均复杂度与平滑分析结论能否闭式给出，并由对偶间隙与 Renegar 条件数判定解的数值可靠性」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Klee–Minty 最坏情形 2^n 与内点法 O(√n·L) 是已发表结论；平滑分析（Spielman–Teng）是概率结论，只登记其存在性、不构造扰动分布。Renegar 条件数需要 LP 数据与其到 ill-posedness 的距离：未登记为可算公式，只接受调用方显式声明；cond > 1/ε ⇒ undetermined(ill_conditioned)。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod lpcomplex;
pub mod schema;

pub use lpcomplex::{
    duality_gap, evaluate_lpcomplex, interior_point_complexity, klee_minty_worst_case,
    LpComplex, LpComplexError, LpComplexRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_LPCOMPLEX_REQUEST: &str = "atlas.lpcomplex_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_LPCOMPLEX: &str = "atlas.lpcomplex/1";

#[cfg(test)]
mod tests;
