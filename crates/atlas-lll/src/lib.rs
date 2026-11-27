//! atlas-lll —— 格基约化与 LLL 算法的逼近界（K 系列 K22 裁决的接入）。
//!
//! K22 的裁决是 `schema`：对象是「给定显式格基 B，LLL/BKZ 约化后的基质量（正交性缺陷、第一逐次极小逼近因子）能否由 2^{(n−1)/2} 型界闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! LLL 的 `‖b₁‖ ≤ 2^{(n−1)/2} λ₁` 与正交性缺陷 `2^{n(n−1)/4}` 是标准结果；BKZ 的块大小依赖是启发式（GSA），未登记为定理，请求 BKZ ⇒ `undetermined(bkz_heuristic_not_registered)`。与 M11、M10 不混。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod lll;
pub mod schema;

pub use lll::{
    approximation_factor_bound, evaluate_lll, orthogonality_defect_bound, Lll, LllError,
    LllRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_LLL_REQUEST: &str = "atlas.lll_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_LLL: &str = "atlas.lll/1";

#[cfg(test)]
mod tests;
