//! atlas-race —— 并发与数据竞争检测（K 系列 K64 裁决的接入）。
//!
//! K64 的裁决是 `边`：对象是「给定显式 happens-before 图与访问事件，数据竞争的判定与检测复杂度能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 数据竞争判定的 `O(事件数·锁集数)` 与 happens-before 的传递闭包是标准结果；**lockset 分析的高误报率未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod race;
pub mod schema;

pub use race::{
    RaceError, RaceRequest, Race, detection_complexity, evaluate_race, race_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_RACE_REQUEST: &str = "atlas.race_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_RACE: &str = "atlas.race/1";

#[cfg(test)]
mod tests;
