//! atlas-provenance —— 身份与见证解析。
//!
//! Atlas 的每个值都要能指回模型、语料、条件、对象与执行。身份逻辑此前散在
//! `ValueIdentity`、bundle 的 `model_hash`、backend manifest、store 摘要、envelope 的
//! cache identity 和 compute 的 witness 检查里；跨产物比较还要调用方手工递见证。
//! 本组件把这些**判定内核**收成一个注册组件：引用 → 身份 / 强度 / 见证 / 歧义。
//!
//! 身份判定采用以下证据等级。
//! - **同名不证明同一**：只有名字证据时结论一律 `unknown`。
//! - **短哈希不得升级为完整权重身份**：强度分级 `full_content_digest` /
//!   `short_or_declared` / `missing` / `unknown_algorithm`，短摘要相等最多 `unknown`。
//!   摘要算法的完整长度是**输入数据**（`digest_algorithms`），源码里没有 sha256/64 这种表。
//! - **缺见证只能 `unknown`**：不猜、不借「看起来像」的过去记录。
//! - **冲突见证保留 `incomparable`**：同一 subject 上有互相矛盾的见证时全部留下，
//!   不挑「更可信的那个」。
//! - 缺 corpus / condition 等适用维度时整体状态是 `undetermined`，逐 subject 判定仍保留。
//!
//! 本组件不是权限系统，也不判定「哪个模型更好」；它只报告身份证据能支持到哪一步。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;
mod contract;
mod identity;
mod resolve;

#[cfg(test)]
mod tests;

pub use contract::*;
pub use identity::*;
pub use resolve::*;

/// 身份契约：subject / kind / digest / basis / strength / applicability。
pub const SCHEMA_IDENTITY: &str = "atlas.identity/1";
/// resolve 请求契约。
pub const SCHEMA_REQUEST: &str = "atlas.provenance_request/1";
/// resolve 结果契约。
pub const SCHEMA_RESOLUTION: &str = "atlas.provenance_resolution/1";
/// compare 请求契约。
pub const SCHEMA_COMPARE_REQUEST: &str = "atlas.identity_compare_request/1";
/// compare 结果契约。
pub const SCHEMA_COMPARISON: &str = "atlas.identity_comparison/1";
/// witness 请求契约。
pub const SCHEMA_WITNESS_REQUEST: &str = "atlas.provenance_witness_request/1";
/// 见证记录契约。
pub const SCHEMA_WITNESS: &str = "atlas.provenance_witness/1";
