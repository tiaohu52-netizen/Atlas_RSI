//! atlas-tensorrank —— 张量分解的秩、唯一性与不可判定性（K 系列 K15 裁决的接入）。
//!
//! K15 的裁决是 `边（含 no-go）`：对象是「给定显式小张量，CP/Tucker 秩、border rank 与唯一性能否计算，并给出张量秩 NP-hard 的严格边界与矩阵 SVD 最优性的失效条件」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! **张量秩一般不可高效计算**（Håstad NP-complete；Hillar–Lim）。本模块只登记上界与 no-go 语义，请求精确 CP/border rank 一律 `undetermined(tensor_rank_nphard)`，不成为求解器组件、不用矩阵 SVD 冒充。矩阵 Eckart–Young 最优性在张量情形失效。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod tensorrank;
pub mod schema;

pub use tensorrank::{
    cp_rank_upper_bound, evaluate_tensorrank, multilinear_rank_bounds, TensorRank,
    TensorRankError, TensorRankRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_TENSORRANK_REQUEST: &str = "atlas.tensorrank_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_TENSORRANK: &str = "atlas.tensorrank/1";

#[cfg(test)]
mod tests;
