//! atlas-pdestab —— 偏微分方程离散化的稳定性（von Neumann / CFL / Lax）（K 系列 K25 裁决的接入）。
//!
//! K25 的裁决是 `边`：对象是「给定显式 PDE 与有限差分/谱离散，放大因子、CFL 条件与 Lax 等价定理能否闭式给出，并判定离散是否稳定/收敛」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! von Neumann 判据 |g(θ)| ≤ 1、CFL 条件 c·Δt/Δx ≤ C 与 Lax 等价定理（相容+稳定⇔收敛）是标准结果；Lax 定理的「相容」是格式属性、需截断误差分析 ⇒ 只接受调用方声明。|g|>1 ⇒ undetermined(unstable)。与 K24、K31 不混。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod pdestab;
pub mod schema;

pub use pdestab::{
    cfl_number, evaluate_pdestab, PdeStab, PdeStabError, PdeStabRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_PDESTAB_REQUEST: &str = "atlas.pdestab_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_PDESTAB: &str = "atlas.pdestab/1";

#[cfg(test)]
mod tests;
