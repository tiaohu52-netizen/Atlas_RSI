//! 投机解码测量（G3）：DSpark/推测解码的接受率与草稿分歧读数。
//!
//! 投机解码（speculative decoding）用廉价草稿模型先猜 K 个 token，目标模型
//! 一次前向并行验证。核心测量对象：
//!
//! - **接受率**：草稿 token 被目标模型接受的比例（含逐位置接受率）；
//! - **草稿-目标分歧**：草稿与目标的 logits/分布差异（前向分歧）；
//! - **每 token 开销**：草稿成本 vs 验证成本的比值（加速比的分子）；
//! - **窗口截断影响**：固定历史窗口（DSpark Triton 内核的 `window`）对草稿质量的影响。
//!
//! 本 crate 是**纯算术消费端**：接受率/分歧的原始读数由 worker 或执行器产出
//! （L1），本 crate 只做聚合与判定（L2/L3）。不加载模型、不执行前向。
//!
//! 边界（与 ATLAS.md 一致）：所有阈值（如「接受率低于 X 则不用草稿」）都是
//! **调用方声明**——Atlas 不替用户决定投机解码是否值得。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;

mod decoding;
pub use decoding::*;

/// 逐位置接受率产物 schema id。
pub const SCHEMA_ACCEPTANCE_PROFILE: &str = "atlas.acceptance_profile/1";
/// 请求 schema id。
pub const SCHEMA_ACCEPTANCE_REQUEST: &str = "atlas.acceptance_request/1";
/// 草稿-目标分歧产物 schema id。
pub const SCHEMA_DRAFT_DIVERGENCE: &str = "atlas.draft_divergence/1";
/// 窗口截断影响产物 schema id。
pub const SCHEMA_WINDOW_IMPACT: &str = "atlas.window_impact/1";
