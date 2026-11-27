//! atlas-qmc —— 拟蒙特卡洛与差异度理论（K 系列 K27 裁决的接入）。
//!
//! K27 的裁决是 `边`：对象是「给定显式被积函数与点集，Koksma–Hlawka 不等式、星偏差与 QMC 误差能否闭式界定，并与 MC 的 O(1/√n) 比较」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Koksma–Hlawka |I−Q| ≤ V(f)·D*_n、Sobol/Halton 的 (log n)^d/n 型界与 MC 的 1/√n 是标准结果；星偏差的 Roth 下界常数未登记。n<2 / d=0 / 负变差 ⇒ undetermined。与 M19（概率集中）、K26（确定性求积）不混。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod qmc;
pub mod schema;

pub use qmc::{
    evaluate_qmc, koksma_hlawka_bound, mc_rate, sobol_star_discrepancy, Qmc, QmcError,
    QmcRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_QMC_REQUEST: &str = "atlas.qmc_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_QMC: &str = "atlas.qmc/1";

#[cfg(test)]
mod tests;
