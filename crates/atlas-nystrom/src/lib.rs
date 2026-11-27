//! atlas-nystrom —— 核方法与 Nyström 近似的误差界（K 系列 K21 裁决的接入）。
//!
//! K21 的裁决是 `边`：对象是「给定显式核矩阵 K 与秩预算 k，Nyström / 随机傅里叶特征（RFF）近似的误差能否由杠杆值/谱尾闭式界定，并与精确核比较」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Nyström 抽样界 `tail_sq + (n/k)·Σℓ_i²`（Drineas–Mahoney 型）与 RFF 的 JL 型失败概率是已发表结果；精确杠杆值需要核矩阵，未声明 ⇒ 只给基线界。与 K12（一般矩阵随机 SVD）、K2（确定性最优）不混。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod nystrom;
pub mod schema;

pub use nystrom::{
    baseline_error_sq_bound, evaluate_nystrom, leverage_error_sq_bound,
    rff_failure_probability, Nystrom, NystromError, NystromRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_NYSTROM_REQUEST: &str = "atlas.nystrom_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_NYSTROM: &str = "atlas.nystrom/1";

#[cfg(test)]
mod tests;
