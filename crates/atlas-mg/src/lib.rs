//! atlas-mg —— 多重网格方法与多重网格复杂度（K 系列 K19 裁决的接入）。
//!
//! K19 的裁决是 `边`：对象是「给定显式网格 PDE 离散与光滑算子，V/W-cycle 多重网格的收敛因子、平滑性质与运算量能否由两网格分析闭式界定」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 两网格收敛因子 `ρ_TG ≤ 1 − 1/(C·κ)` 与 V-cycle 运算量 `O(n)` 是标准结果；W-cycle 的 `n log n` 因子是常见量级、随问题类变化。`C·κ ≤ 1` ⇒ `undetermined(two_grid_vacuous)`；`μ ≥ 1` ⇒ `undetermined(smoother_diverges)`。与 K10（单网格迭代）、K13（直接法）不混。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod mg;
pub mod schema;

pub use mg::{
    evaluate_mg, two_grid_factor_bound, v_cycle_order, w_cycle_order, Mg, MgError,
    MgRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_MG_REQUEST: &str = "atlas.mg_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_MG: &str = "atlas.mg/1";

#[cfg(test)]
mod tests;
