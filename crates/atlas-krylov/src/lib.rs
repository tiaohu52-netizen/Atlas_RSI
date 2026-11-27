//! atlas-krylov —— Krylov 子空间迭代的谱收敛界（K 系列 K39 裁决的接入）。
//!
//! K39 的裁决是 `边`：对象是「给定显式条件数 `κ` 与迭代数 `k`，CG 的 A-范数误差界
//! 能否闭式给出；GMRES 无通用闭式界时能否诚实 `undetermined`」。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_KRYLOV_CONVERGENCE_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_KRYLOV_CONVERGENCE`]（产物）；
//! - 一个 estimator 名：`krylov_spectral_convergence`（与 **K10** 的定常迭代谱半径、
//!   **K1** 的直接法后向误差界均不混；建边四条件之 4）；
//! - 一组纯函数（[`krylov::cg_convergence_factor`] / [`krylov::cg_error_bound`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的条件数 `κ`、迭代数 `k` 与方法名。本 crate 不读 safetensors/GGUF
//! payload，不加载任何模型，不执行迭代或矩阵-向量乘；真实矩阵谱 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! CG 的 A-范数误差界 `‖e_k‖_A/‖e_0‖_A ≤ 2·((√κ−1)/(√κ+1))^k` 是 Hestenes–Stiefel /
//! Krylov 界；`k = 0` 时上界为 2（定义）。**GMRES 的收敛率不能由 κ 单独闭式给出**
//! （Greenbaum）：本 crate 对 GMRES 一律产出 `undetermined(gmres_needs_spectrum)`，
//! **不**用 CG 率冒充。`κ ≤ 1` ⇒ `undetermined`；缺字段 ⇒ `missing`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod krylov;
pub mod schema;

pub use krylov::{
    cg_convergence_factor, cg_error_bound, evaluate_krylov, Krylov, KrylovError, KrylovRequest,
    METHODS,
};

/// Krylov 收敛请求端口的载荷标识。
pub const SCHEMA_KRYLOV_CONVERGENCE_REQUEST: &str = "atlas.krylov_convergence_request/1";
/// Krylov 收敛读数的 schema 标识。
pub const SCHEMA_KRYLOV_CONVERGENCE: &str = "atlas.krylov_convergence/1";

#[cfg(test)]
mod tests;
