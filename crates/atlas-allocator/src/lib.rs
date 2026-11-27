//! atlas-allocator —— 内存管理与分配器碎片界（K 系列 K61 裁决的接入）。
//!
//! K61 的裁决是 `边`：对象是「给定显式块大小分布与分配序列，分配器的碎片界与失败概率能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 最坏情况碎片 `≤ (max/min − 1)·堆大小`（伙伴系统型）与首次适配的渐近碎片率是标准结果；**具体分配器的常数依赖实现** ⇒ 未登记。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod allocator;
pub mod schema;

pub use allocator::{
    AllocatorError, AllocatorRequest, Allocator, fragmentation_bound, evaluate_allocator,
    allocator_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_ALLOCATOR_REQUEST: &str = "atlas.allocator_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_ALLOCATOR: &str = "atlas.allocator/1";

#[cfg(test)]
mod tests;
