//! atlas-access-level —— 访问层级 / 能力类型演算（LP3 研究线的接入）。
//!
//! LP3 的题目是把 J BRIEF 的「访问层级 L0–L5」散文升成**类型**，供
//! `capability.negotiate` 推理「访问级别 k 能答到哪」。本 crate 把它落成：
//!
//! - 一份输入 kind [`schema::SCHEMA_ACCESS_LEVEL`]：调用方**声明**每个层级的面名、
//!   状态、可产 schema 清单、证据等级与它隐含的更低层级（全部是数据，开放词表）；
//! - 一份产物 kind [`schema::SCHEMA_ACCESS_LEVEL_REPORT`]：逐层级的可答性与可产 schema、
//!   逐目标量的结论、以及一条 `atlas.capability_request/1` 片段（喂给 negotiate，**不替代**它）。
//!
//! # 层级开放（G1）
//!
//! 层级名是 `String`，**不是**闭合枚举：`L0`..`L5` 只是约定，任何声明值都接受。
//! 未知层级 ⇒ `undetermined`，绝不塞进一张硬编码名单。层级之间的强度关系由调用方声明的
//! `implies` 数据给出（如 L3 隐含 L0/L1/L2），本 crate 不预设任何拓扑。
//!
//! # 零模型、零 payload
//!
//! 本 crate 不读 safetensors/GGUF payload，不加载任何模型，不执行前向/反向。
//! 「哪些 schema 可产」由调用方按层级**声明**；本 crate 只做类型演算与四态诚实协议。
//!
//! # 四态诚实协议（G3）
//!
//! - 层级未声明 / 不可用 / 未确定 ⇒ `undetermined`（**不默认可用**）；
//! - 目标量声明 `unidentifiable` ⇒ `undetermined`（定义保留，有后端也不变）；
//! - 缺 `tolerance` 之类的界 ⇒ `undetermined`（**不补 0**）。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod access_level;
pub mod schema;

pub use access_level::*;

#[cfg(test)]
mod tests;

/// 访问层级声明 kind（输入端口）。
pub const SCHEMA_ACCESS_LEVEL: &str = "atlas.access_level_contract/1";
/// 访问层级演算产物 kind。
pub const SCHEMA_ACCESS_LEVEL_REPORT: &str = "atlas.access_level_report/1";
