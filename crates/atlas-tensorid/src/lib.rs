//! atlas-tensorid —— 张量分解的可辨识性与秩（ML 理论轴）（K 系列 K93 裁决的接入）。
//!
//! K93 的裁决是 `schema`：对象是「给定显式张量维度，CP 分解的可辨识性与秩上界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Kruskal 型可辨识性条件（k-rank 和）与 CP 秩上界 `min_i prod_{j≠i} d_j` 是标准结果；**精确秩的 NP-hard 性见 K15**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod tensorid;
pub mod schema;

pub use tensorid::{
    TensorIdError, TensorIdRequest, TensorId, cp_rank_upper_bound, evaluate_tensorid,
    tensorid_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_TENSORID_REQUEST: &str = "atlas.tensorid_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_TENSORID: &str = "atlas.tensorid/1";

#[cfg(test)]
mod tests;
