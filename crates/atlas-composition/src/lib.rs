//! atlas-composition —— 残差组合交互测量（P2）。
//!
//! 多模块沿深度或管线组合时，输出是否可加？这是 Loop-MoE 实验的核心发现：
//! 两个 LoRA expert 沿深度双 pass 时 NLL 爆炸，说明**残差组合是非加性的**。
//! 本 crate 把这种非加性残差作为一等读数：
//!
//! - [`CompositionArms`]：四臂读数（base / A / B / AB），由 worker 前向产出（L1）；
//! - [`evaluate_interaction`]：纯函数算交互项 `y_AB − y_A − y_B + y_0`（L2）；
//! - [`CompositionReading`]：逐位置非加性读数（L2）+ 可加性判定（L3）。
//!
//! 边界（与 ATLAS.md 一致）：纯算术；不加载模型、不执行前向、不训练。
//! 四臂读数由 worker 的组合调度产出（L1），本 crate 只做算术。
//!
//! 扩展点：支持 N>2 模块的 **逐对交互矩阵**（PairMatrix）和
//! **管线拓扑**（pipeline：A 的输出作为 B 的输入）——
//! 通过 [`CompositionTopology`] 声明，消费方可扩展。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;

mod interaction;
pub mod topology;

pub use interaction::*;
pub use topology::*;

/// 组件版本。
pub const VERSION: &str = "1";

/// 产物 schema id。
pub const SCHEMA_COMPOSITION_READING: &str = "atlas.composition_reading/1";
/// 请求 schema id。
pub const SCHEMA_COMPOSITION_REQUEST: &str = "atlas.composition_request/1";
/// 拓扑声明 schema id。
pub const SCHEMA_COMPOSITION_TOPOLOGY: &str = "atlas.composition_topology/1";
