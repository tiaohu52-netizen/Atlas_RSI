//! atlas-eig —— 特征值条件数、伪谱与非正规性（K 系列 K11 裁决的接入）。
//!
//! K11 的裁决是 `边`：对象是「给定显式矩阵 `A` 与特征向量矩阵 `X`，特征值条件数（Wilkinson）、
//! 伪谱 `Λ_ε(A) = {z : ‖(A−zI)⁻¹‖ ≥ 1/ε}` 与 resolvent 增长能否闭式/可算给出，并据此判定
//! 特征值扰动是否受控（Bauer–Fike、Kreiss 定理、幂有界性）」。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_EIGEN_CONDITION_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_EIGEN_CONDITION`]（产物）；
//! - 一个 estimator 词表项：`eigen_condition`（与 K2 的奇异值/子空间扰动、K9 的 RMT 谱分布、
//!   J1 的 payload 实测谱分列；建边四条件之 4）；
//! - 一组纯函数（[`eig::eigenvalue_condition_numbers`] / [`eig::bauers_fike_bound`] /
//!   [`eig::departure_from_normality`] / [`eig::resolvent_norm_frobenius`] /
//!   [`eig::pseudospectrum_contains`] / [`eig::power_boundedness`] …）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的矩阵与特征向量。本 crate 不读 safetensors/GGUF payload，
//! 不加载任何模型，不执行前向；真实模型的特征系统 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 伪谱是**范数相关**的：本 crate 显式声明用 Frobenius 或谱范数，并在产物里点名，
//! 不混用、不冒充「伪谱本身」。`z` 是奇点 ⇒ `undetermined(resolvent_singular)`；
//! 特征向量矩阵奇异 ⇒ `undetermined(singular_eigenvector_basis)`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod eig;
pub mod schema;
pub mod svd;

pub use eig::{
    bauers_fike_bound, departure_from_normality, eigenvalue_condition_numbers,
    evaluate_eigen_condition, invert, power_boundedness, pseudospectrum_contains,
    resolvent_norm_frobenius, resolvent_norm_spectral, spectral_norm, EigenCondition,
    EigenConditionRequest, EigError, Matrix,
};
pub use svd::{singular_values, Svd, SvdError};

/// 特征系统条件请求的 schema 标识。
pub const SCHEMA_EIGEN_CONDITION_REQUEST: &str = "atlas.eigen_condition_request/1";
/// 特征系统条件读数的 schema 标识。
pub const SCHEMA_EIGEN_CONDITION: &str = "atlas.eigen_condition/1";

#[cfg(test)]
mod tests;
