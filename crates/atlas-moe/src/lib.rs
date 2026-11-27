//! atlas-moe —— MoE 路由负载分布与容量算术（K 系列 K69 裁决的接入）。
//!
//! K69 的裁决是 `边`：对象是「由显式 router logits（KA0）经 top-k 组合 → 每专家负载向量 →
//! 容量—丢弃曲线 / 最小零丢弃容量 / iid-null 参照 / aux-loss」这组闭式函数。
//! 本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_MOE_LOAD_REQUEST`]（输入声明，L0）、
//!   [`schema::SCHEMA_MOE_LOAD`]（读数产物，L1/L2）；
//! - 一组纯函数（[`moe::top_k_loads`] / [`moe::load_stats`] / [`moe::drop_rate`] /
//!   [`moe::null_drop_expectation`] / [`moe::aux_loss`] …）；
//! - 一个 estimator 词表项：`analytic_moe_load`（与 `numeric_reduction`（K0）、
//!   `analytic_null_model`（K9）、`analytic_update_dynamics`（K7）分列；建边四条件之 4）。
//!
//! # 零模型、零 payload
//!
//! 输入是**已给定**的显式 router logits 矩阵、显式负载向量或显式 `(T,E,k,c)` 声明。
//! 本 crate 不读 safetensors/GGUF payload，不加载任何模型，不执行前向。
//!
//! # 诚实边界
//!
//! - **token 级丢弃率不能由负载向量确定** ⇒ `undetermined(token_level_drop_underdetermined)`；
//!   要算它必须给出显式 `selections`（联合选择矩阵）。
//! - **`α·k` 不是 aux-loss 的下界**，只是**均匀路由参照值**；存在合法 `(R,k)` 使
//!   `Σ_e f_e·P_e < k/E`。本 crate 只报精确值与均匀参照，不报下界。
//! - `k > E` ⇒ `undetermined(top_k_exceeds_experts)`；`c ≤ 0` ⇒ `undetermined(nonpositive_capacity_factor)`；
//!   `logits` 与 `loads` 不一致 ⇒ `undetermined(logits_loads_mismatch)`；
//!   容量约定 / 加权方式未声明 ⇒ `missing`（**不得默认**）。
//!
//! # 公式单一实现（P0-B）
//!
//! 闭式读数（负载占比 / 熵 / CV / 死专家 / 容量—丢弃 / iid-null 参照 / 均匀 aux
//! 参照）经 `atlas_compute::exec` 公共执行切片取值，公式失败如实 `undetermined`，
//! 不回退手写算式；绑定表与未登记项（top-k 组合、二项有限和、aux-loss 概率平均、
//! token 级丢弃、floor 容量约定）见 [`moe`] 模块文档。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod moe;
pub mod schema;

pub use moe::{
    aux_loss, aux_loss_uniform_reference, capacity, dropped_assignments, drop_rate, evaluate_moe_load,
    load_stats, min_zero_drop_capacity, null_cv, null_dead_expectation, null_drop_expectation,
    token_level_drop_rate, top_k_loads, CapacityConvention, LoadStats, LoadWeighting, MoeError,
    MoeLoad, MoeRequest,
};

/// MoE 负载请求的 schema 标识。
pub const SCHEMA_MOE_LOAD_REQUEST: &str = "atlas.moe_load_request/1";
/// MoE 负载读数的 schema 标识。
pub const SCHEMA_MOE_LOAD: &str = "atlas.moe_load/1";

#[cfg(test)]
mod tests;
