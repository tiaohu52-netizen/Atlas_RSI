//! atlas-aderr —— 自动微分的舍入误差算术（K 系列 K38 裁决的接入）。
//!
//! K38 的裁决是 `边`：对象是「给定显式计算图的逐算子条件数、单位舍入与算子数，
//! 前向累积与反向累积的一阶舍入误差界能否闭式给出，并判定最优模式」。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_AD_ERROR_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_AD_ERROR`]（产物）；
//! - 一个 estimator 名：`ad_rounding_error`（与 **K29** 的 AD **代价**、**K5** 的单算子
//!   FLOPs/字节均不混；建边四条件之 4）；
//! - 一组纯函数（[`aderr::forward_error_bound`] / [`aderr::reverse_error_bound`] /
//!   [`aderr::optimal_mode`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的逐算子条件数、单位舍入 `u`、算子数与反向累积因子。本 crate 不读
//! safetensors/GGUF payload，不加载任何模型，不执行前向/反向，也不实现具体 AD 引擎。
//! 真实模型计算图与激活 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 一阶舍入误差界 `u·Σκᵢ`（前向）与 `u·Σκᵢ·f_rev`（反向）是标准条件数型一阶界；
//! `reverse_factor` 由输入声明（缺省 1.0），**不硬编码**。`n_ops = 0`、`u < 0`、
//! 条件数非有限或 `op_conditions` 长度与 `n_ops` 不一致 ⇒ `undetermined`；缺字段 ⇒
//! `missing`。与 **K29** `cost.adcost`（AD **代价**）划界：本 crate 是 AD **舍入误差**算术。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod aderr;
pub mod schema;

pub use aderr::{
    evaluate_aderr, forward_error_bound, optimal_mode, reverse_error_bound, Aderr, AderrError,
    AderrRequest,
};

/// AD 舍入误差请求端口的载荷标识。
pub const SCHEMA_AD_ERROR_REQUEST: &str = "atlas.ad_error_request/1";
/// AD 舍入误差读数的 schema 标识。
pub const SCHEMA_AD_ERROR: &str = "atlas.ad_error/1";

#[cfg(test)]
mod tests;
