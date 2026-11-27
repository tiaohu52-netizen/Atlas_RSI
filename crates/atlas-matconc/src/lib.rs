//! atlas-matconc —— 矩阵浓度不等式（K 系列 K20 裁决的接入）。
//!
//! K20 的裁决是 `边`：对象是「给定显式独立随机矩阵和，矩阵 Bernstein / Freedman 型尾界能否
//! 闭式给出，并与标量浓度（M19）区分其维数依赖」。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_MATCONC_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_MATCONC`]（产物）；
//! - 一个 estimator 名：`matrix_concentration_tail`（与 **M19** 的标量集中、**K9** 的
//!   谱分布均不混；建边四条件之 4）；
//! - 一组纯函数（[`matconc::bernstein_failure`] / [`matconc::hoeffding_failure`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的维数、方差代理、几乎必然界与阈值。本 crate 不读 safetensors/GGUF
//! payload，不加载任何模型，不构造随机矩阵；真实随机矩阵来自模型 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! **维数依赖 `d` 是矩阵值特有的**：`d·exp(−t²/(2σ²+2Rt/3))` 的 `d` 因子与标量 Bernstein
//! 的常数因子不可混。界 `≥ 1` 时产物标 `vacuous`，不冒充有效尾界。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod matconc;
pub mod schema;

pub use matconc::{
    bernstein_failure, evaluate_matconc, hoeffding_failure, MatConc, MatConcError, MatConcRequest,
    KINDS,
};

/// 矩阵浓度请求端口的载荷标识。
pub const SCHEMA_MATCONC_REQUEST: &str = "atlas.matconc_request/1";
/// 矩阵浓度读数的 schema 标识。
pub const SCHEMA_MATCONC: &str = "atlas.matconc/1";

#[cfg(test)]
mod tests;
