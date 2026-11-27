//! atlas-adcost —— 自动微分的算术与复杂度（K 系列 K29 裁决的接入）。
//!
//! K29 的裁决是 `边`：对象是「给定显式计算图，前向/反向模式 AD 的乘法代价、内存与
//! checkpointing 权衡能否闭式给出，并判定梯度计算的最优模式」。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_ADCOST_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_ADCOST`]（产物）；
//! - 一个 estimator 名：`ad_mode_cost`（与 **K5** 的单算子 FLOPs/字节、**K6** 的实现等价
//!   比较均不混；建边四条件之 4）；
//! - 一组纯函数（[`adcost::forward_flops`] / [`adcost::reverse_flops_bound`] /
//!   [`adcost::full_jacobian_forward`] / [`adcost::full_jacobian_reverse`] /
//!   [`adcost::optimal_mode`] / [`adcost::checkpoint_memory_words`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的图拓扑规模与 checkpointing 策略声明。本 crate 不读 safetensors/GGUF
//! payload，不加载任何模型，不执行前向/反向，也不实现具体的 checkpoint 调度（Revolve 等）。
//! 真实模型计算图与激活 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 反向模式 `≤ 4×` 是 **Griewank 界**；`O(√n)` checkpointing 内存律是
//! **Griewank–Walther** 最优调度律（`2√n` 字），只登记律、不实现调度。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod adcost;
pub mod schema;

pub use adcost::{
    checkpoint_memory_words, evaluate_adcost, forward_flops, full_jacobian_forward,
    full_jacobian_reverse, optimal_mode, reverse_flops_bound, AdCost, AdCostError, AdCostRequest,
    CHECKPOINT_TIME_FACTOR, GRIEWANK_REVERSE_FACTOR,
};

/// AD 代价请求端口的载荷标识。
pub const SCHEMA_ADCOST_REQUEST: &str = "atlas.adcost_request/1";
/// AD 代价读数的 schema 标识。
pub const SCHEMA_ADCOST: &str = "atlas.adcost/1";

#[cfg(test)]
mod tests;
