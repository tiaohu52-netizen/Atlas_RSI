//! atlas-cacheio —— 缓存无关算法的 I/O 计数（K 系列 K45 裁决的接入）。
//!
//! K45 的裁决是 `边`：对象是「给定显式问题规模与内存/块参数，缓存无关算法的 I/O 次数能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 缓存无关矩阵乘法的 I/O 界 `O(n³/(M^{1/2}B))`（Hong–Kung 型）与扫描的 `O(N/B)` 是标准结果；**精确常数依赖布局** ⇒ 只登记 leading 阶。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cacheio;
pub mod schema;

pub use cacheio::{
    CacheIoError, CacheIoRequest, CacheIo, matmul_io, scan_io, evaluate_cacheio,
    cacheio_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_CACHEIO_REQUEST: &str = "atlas.cacheio_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_CACHEIO: &str = "atlas.cacheio/1";

#[cfg(test)]
mod tests;
