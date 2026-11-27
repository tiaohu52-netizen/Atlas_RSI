//! atlas-mixprec —— 混合精度迭代精化与精度选择（K 系列 K18 裁决的接入）。
//!
//! K18 的裁决是 `schema`：对象是「给定显式线性系统、条件数 `κ` 与可用精度集合 `{u_i}`，
//! 迭代精化的收敛条件、所需最低精度与 LU 因子精度能否闭式给出，并判定何时
//! 『单精度分解 + 双精度残差』可收敛」。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_MIXPREC_BOUND_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_MIXPREC_BOUND`]（产物）；
//! - 一个 estimator 名：`iterative_refinement_convergence`（与 K0 的**单次归约算术误差**、
//!   K1 的**后向误差证书**、K5 的**算子代价**均不混；建边四条件之 4）；
//! - 一组纯函数（[`mixprec::convergence_factor`] / [`mixprec::fixed_point_error`] /
//!   [`mixprec::required_lu_precision`] / [`mixprec::iterations_to_tolerance`] /
//!   [`mixprec::select_lu_precision`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的条件数与单位舍入声明。本 crate 不读 safetensors/GGUF payload，
//! 不加载任何模型，不执行 LU 分解或迭代；真实模型矩阵 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 收敛条件 `κ·u_lu < 1` 是 Carson–Higham 三精度迭代精化的**充分条件**；本 crate 只登记
//! 标准不动点分析（收敛因子 `κ·u_lu`、极限相对误差 `κ·u_r/(1−κ·u_lu)`），**不**把含更新
//! 精度 `u_x` 的完整定理界冒充为已登记定理。`κ·u_lu ≥ 1` ⇒ `undetermined(no_convergence)`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod mixprec;
pub mod schema;

pub use mixprec::{
    convergence_factor, evaluate_mixprec, fixed_point_error, iterations_to_tolerance,
    required_lu_precision, select_lu_precision, MixprecBound, MixprecError, MixprecRequest,
};

/// 混合精度迭代精化界请求端口的载荷标识。
pub const SCHEMA_MIXPREC_BOUND_REQUEST: &str = "atlas.mixprec_bound_request/1";
/// 混合精度迭代精化界读数的 schema 标识。
pub const SCHEMA_MIXPREC_BOUND: &str = "atlas.mixprec_bound/1";

#[cfg(test)]
mod tests;
