//! atlas-fmm —— 快速多极子方法与 N 体问题复杂度（K 系列 K30 裁决的接入）。
//!
//! K30 的裁决是 `边`：对象是「给定显式点集与核函数，FMM / Barnes–Hut 的运算量、误差界与自适应判据能否闭式给出，并与直接求和 O(N²) 比较」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! FMM O(N)、Barnes–Hut opening angle 误差 O(θ²) 与 p 阶截断误差 (a/r)^p 是标准结果；核独立 FMM 的等价核界未登记（依赖具体核）。θ ≤ 0 / a/r ≥ 1 / p < 1 ⇒ undetermined。与 K5、K13 不混。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod fmm;
pub mod schema;

pub use fmm::{
    barnes_hut_error, direct_flops_order, evaluate_fmm, fmm_flops_order,
    truncation_error, Fmm, FmmError, FmmRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_FMM_REQUEST: &str = "atlas.fmm_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_FMM: &str = "atlas.fmm/1";

#[cfg(test)]
mod tests;
