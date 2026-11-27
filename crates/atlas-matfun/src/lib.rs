//! atlas-matfun —— 矩阵函数的计算与条件数（K 系列 K17 裁决的接入）。
//!
//! K17 的裁决是 `边`：对象是「给定显式矩阵 A，exp/log/sign/sqrt 等矩阵函数的 Fréchet 导数条件数、scaling-and-squaring / Padé 误差界能否闭式给出，并判定函数求值的数值可靠性」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! `‖exp(A)‖ ≤ exp(‖A‖)` 与条件数定义 `κ_f(A) = ‖L_f(A)‖·‖A‖/‖f(A)‖` 是 Higham 的标准结果；Padé [p/p] 逼近的误差阶 `2p+1` 是已发表结论。`sign(A)` 的 Newton 迭代收敛当且仅当 A 无虚轴特征值：需要谱，未声明谱 ⇒ `undetermined(sign_needs_spectrum)`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod matfun;
pub mod schema;

pub use matfun::{
    condition_number, evaluate_matfun, exp_norm_bound, sign_newton_converges, MatFun,
    MatFunError, MatFunRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_MATFUN_REQUEST: &str = "atlas.matfun_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_MATFUN: &str = "atlas.matfun/1";

#[cfg(test)]
mod tests;
