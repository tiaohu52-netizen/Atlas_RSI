//! atlas-sparsefill —— 稀疏矩阵消去法与填充（fill-in）的图理论（K 系列 K13 裁决的接入）。
//!
//! K13 的裁决是 `边`：对象是「给定显式稀疏模式（图 G），稀疏 Cholesky/LU 的填充、消去树高度与运算量能否由图的分离器/树宽闭式界定，并比较 AMD / 嵌套剖分排序的优劣」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 只登记 **2 维网格**上的嵌套剖分律（George 1973）：fill `O(n² log n)`、运算 `O(n³)`、朴素消去 `O(n⁴)`、消去树高度 `log₂ n`、树宽 `= n`。这些是**量级项**，**常数未登记**（定理只给量级）。`grid_dim ≠ 2` ⇒ `undetermined(dim_not_supported)`。与 **K5**（稠密/声明图的 FLOPs/字节）不混。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod sparsefill;
pub mod schema;

pub use sparsefill::{
    elimination_height, evaluate_sparsefill, fill_order, flops_order, grid_treewidth,
    max_fill_degree_lower_bound, naive_flops_order, SparseFill, SparseFillError,
    SparseFillRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_SPARSEFILL_BOUND_REQUEST: &str = "atlas.sparsefill_bound_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_SPARSEFILL_BOUND: &str = "atlas.sparsefill_bound/1";

#[cfg(test)]
mod tests;
