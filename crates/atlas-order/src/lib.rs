//! atlas-order —— 多轴偏序上的前沿与不可比结构（M 系列 M6 裁决的接入）。
//!
//! M6 的裁决是 `组件`：对象是「给定调用方声明的候选集与轴读数，多轴偏序的全局不变量
//! （极大元前沿、反链、Dilworth 宽度、最小链分解、Mirsky 分层、线性扩展，以及
//! 『哪几对因真实权衡不可比 / 哪几对只因缺读数不可比』的二分）能否被结构化地求出」。
//! 本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_ORDER_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_ORDER_REPORT`]（产物）；
//! - 四个 operation：`order.frontier` / `order.antichain` / `order.dominance` /
//!   `order.structure`；
//! - 一组纯函数（[`order::evaluate_order`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的候选 id、轴读数与口径摘要。本 crate 不读 safetensors/GGUF
//! payload，不加载任何模型，不生成读数、不做单位换算、不判断可比性（只消费 digest
//! 的字符串相等）。真实模型候选集与未声明的轴 ⇒ `undetermined` / `missing`。
//!
//! # 诚实边界
//!
//! 轴集合由输入声明，内核不认识任何轴名、方向、量子或轴数。量化刻度 `cell(v)=round(v/q)`
//! 是全预序；商掉同格等价类后是真正的偏序，Dilworth / Mirsky / Sperner 只在切片
//! （轴子集 × 口径向量）上适用。空点集、无非有限坐标缺失、无公共可比轴 ⇒
//! `undetermined`；非有限读数与口径不等是**具名缺口**，不静默当不可比。
//! 本 crate 不产出标量总分、不排序、不推荐。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod order;
pub mod schema;

pub use order::{
    evaluate_order, AxisDecl, CandidateDecl, OrderError, OrderReport, OrderRequest, PairReport,
    ReadingDecl, SliceReport, VIEW_ANTICHAIN, VIEW_DOMINANCE, VIEW_FRONTIER, VIEW_STRUCTURE,
};

/// 请求端口的载荷标识。
pub const SCHEMA_ORDER_REQUEST: &str = "atlas.order_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_ORDER_REPORT: &str = "atlas.order_report/1";

#[cfg(test)]
mod tests;
