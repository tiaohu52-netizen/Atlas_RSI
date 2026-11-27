//! atlas-experiment —— 实验定义、预注册计划与协议复核。
//!
//! 本组件补的是「候选解释 → 可反驳实验 → 执行后复核」这一段：
//! Atlas 已有测量、比较与证据组件，但没有一个地方在**执行之前**固定
//! 切分、干预臂、负对照、随机化种子、样本量依据与成功/失败判据；
//! 也没有一个地方在**执行之后**检查实际记录是否仍符合预注册。
//!
//! 边界：
//! - 不执行任何模型（`execution` 恒为 `not_started`，执行走 backend/worker）；
//! - 不计算显著性、不把「有对照」升级成「机制成立」；
//! - 不替换用户给出的假设、判据、成本或访问模式；缺什么就记 `missing`。
//!
//! 硬规则：负对照与判据都是调用方声明的数据，不写进 Rust 常量；
//! 词表（访问模式、臂类型、统计量角色）开放，未知取值原样保留。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;
pub mod worker_contracts;
mod plan;
mod review;

pub use plan::*;
pub use review::*;

/// 实验定义端口标识。
pub const SCHEMA_DEFINITION: &str = "atlas.experiment_definition/1";
/// 预注册计划标识。
pub const SCHEMA_PLAN: &str = "atlas.experiment_plan/1";
/// 执行记录端口标识。
pub const SCHEMA_EXECUTION: &str = "atlas.experiment_execution/1";
/// 复核产物标识。
pub const SCHEMA_REVIEW: &str = "atlas.experiment_review/1";
