//! 见证候选搜索：把「想改动什么」落成一组可执行、可复核、代价已知的候选。
//!
//! 本组件不执行前向、不估计效应、不排序；证据一律经 `EvidenceProvider`
//! 取得，缺读数记 `missing`，缺代价记 `missing`，不补 0。

pub mod provider;
pub mod schema;
mod search;

pub use provider::*;
pub use search::*;

/// 请求契约。`atlas.witness_request/1` 已由 `atlas-envelope` 占用，故加 `search_` 前缀。
pub const SCHEMA_REQUEST: &str = "atlas.witness_search_request/1";
/// 单条候选契约。
pub const SCHEMA_CANDIDATE: &str = "atlas.witness_search_candidate/1";
/// 候选集合契约。
pub const SCHEMA_WITNESS_SET: &str = "atlas.witness_search_set/1";
