//! atlas-netflow —— 网络流与匹配的对偶性（K 系列 K49 裁决的接入）。
//!
//! K49 的裁决是 `边`：对象是「给定显式最大流与最小割容量，max-flow min-cut 对偶与匹配的对偶性能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! max-flow min-cut 等式 `maxflow = mincut`（Ford–Fulkerson）与匹配的 Kőnig 对偶 `最大匹配 = 最小点覆盖`（二分图）是标准结果；**算法的具体增广路径未登记** ⇒ 只接受显式容量。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod netflow;
pub mod schema;

pub use netflow::{
    NetflowError, NetflowRequest, Netflow, duality_gap, evaluate_netflow, netflow_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_NETFLOW_REQUEST: &str = "atlas.netflow_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_NETFLOW: &str = "atlas.netflow/1";

#[cfg(test)]
mod tests;
