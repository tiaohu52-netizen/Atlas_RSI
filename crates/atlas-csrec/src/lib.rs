//! atlas-csrec —— 压缩感知与稀疏恢复的精确恢复条件（K 系列 K32 裁决的接入）。
//!
//! K32 的裁决是 `schema`：对象是「给定显式感知矩阵，互相干、RIP 常数与 `ℓ1` 精确恢复条件
//! 能否闭式/可算给出，并判定 Donoho–Tanner 相变位置」。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_CSREC_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_CSREC`]（产物）；
//! - 一个 estimator 名：`sparse_recovery_condition`（与 **J3** 的剪枝重要性、**K2** 的
//!   低秩近似均不混；建边四条件之 4）；
//! - 一组纯函数（[`csrec::mutual_coherence`] / [`csrec::l0_uniqueness_bound`] /
//!   [`csrec::rip_l1_threshold`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的感知矩阵（或已声明的 RIP 常数）。本 crate 不读 safetensors/GGUF
//! payload，不加载任何模型，不执行 `ℓ1` 最小化；真实感知矩阵来自模型 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! **δ_2k 的一般计算是组合问题（NP-hard）**：请求计算 RIP 常数 ⇒
//! `undetermined(rip_combinatorial)`。**Donoho–Tanner 相变未登记为公式** ⇒
//! `undetermined(dt_phase_transition_not_registered)`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod csrec;
pub mod schema;

pub use csrec::{
    evaluate_csrec, l0_uniqueness_bound, mutual_coherence, rip_l1_threshold, CsRec, CsRecError,
    CsRecRequest,
};

/// 稀疏恢复请求端口的载荷标识。
pub const SCHEMA_CSREC_REQUEST: &str = "atlas.csrec_request/1";
/// 稀疏恢复读数的 schema 标识。
pub const SCHEMA_CSREC: &str = "atlas.csrec/1";

#[cfg(test)]
mod tests;
