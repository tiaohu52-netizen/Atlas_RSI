//! atlas-lowrank —— 低秩近似与扰动理论最优性界（K 系列 K2 裁决的接入）。
//!
//! K2 的裁决是 `边`：每个量都是已存在上游（谱）到已存在下游判据槽的闭式函数。
//! 本 crate 把裁决落成一份边产物 kind（[`schema::SCHEMA_LOWRANK_BOUND`]）与公式登记：
//!
//! - 公式（`crates/atlas-formula/formulas/lowrank.atlas`）：谱范数尾部 `E_2(r)`、
//!   τ-数值秩区间两端、Davis–Kahan `sinΘ` 界；
//! - Rust 纯函数：Frobenius / 核范数尾部（需要尾求和）、最小所需秩（需要扫描）。
//!
//! # 零模型、零 payload
//!
//! 输入是**直接给定的奇异值谱**（降序、非负）与秩预算 / 精度 / 扰动界。
//! 本 crate 不读 safetensors/GGUF payload，不加载任何模型，也不实现 SVD
//! （那是 J1 / 后端的事）。真实模型的谱由 `weights.spectrum` 生产。
//!
//! # 诚实边界
//!
//! 谱未按降序给出 ⇒ 报错（不重排兜底）；`gap ≤ η` ⇒ `undetermined`（附 gap 与 η）；
//! 秩区间宽度 ≥ 1 ⇒ 单点秩问法 `undetermined`（附区间）；
//! 结构约束下的最优低秩近似一般 NP-hard ⇒ 只输出无约束下界参照，约束最优值 `needs_backend`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod lowrank;
pub mod schema;

pub use lowrank::{
    associativity_no_go, evaluate_lowrank, rank_interval, request_from_spectrum, subspace_bound,
    tail_frobenius, tail_nuclear, tail_spectral, LowrankBound, LowrankParams, LowrankRequest,
    Norm, SpectrumPort,
};

/// 低秩界产物的 schema 标识。
pub const SCHEMA_LOWRANK_BOUND: &str = "atlas.lowrank_bound/1";
/// 低秩界请求端口的载荷标识。
pub const SCHEMA_LOWRANK_BOUND_REQUEST: &str = "atlas.lowrank_bound_request/1";

/// 谱端口伴随声明（E1/E2 接线）：`weights.spectrum` 产物携带奇异值，
/// 但范数轴 / 秩预算是**调用方决策**，不由谱推断。独立 schema 让
/// `lowrank.bound` 可以声明 (spectrum, params) 双端口而不改既有请求契约。
pub const SCHEMA_LOWRANK_BOUND_PARAMS: &str = "atlas.lowrank_bound_params/1";

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum LowrankError {
    /// 输入缺失或契约违例（谱未降序、r > p、ε < 0）。
    Missing(String),
    /// 数学不适用（`gap ≤ η`、简并谱下的基唯一问法）。
    Undetermined(String),
    /// 需要约束求解器（结构约束最优低秩近似一般 NP-hard）。
    NeedsBackend(String),
}

impl LowrankError {
    /// 输入缺失或契约违例。
    pub fn missing(reason: impl Into<String>) -> Self {
        LowrankError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        LowrankError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        LowrankError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            LowrankError::Missing(reason)
            | LowrankError::Undetermined(reason)
            | LowrankError::NeedsBackend(reason) => reason,
        }
    }
}

#[cfg(test)]
mod tests;
