//! atlas-handcalc —— 手算的 **loop 通道**，不是一次性零件调用。
//!
//! # 为什么要有这条通道
//!
//! 用户或外部 agent 想手算一个命题时，如果只有「跑一次查询」的入口，
//! 就只能每问一次、查一次、猜一次「还缺什么」。这条通道把「手算」变成一个
//! **可推进的 loop**：
//!
//! - `next` 持续命名**下一条缺失边**（不是把全部缺口一次倒出来）；
//! - `step` 只接受**当前边**的证据，写回台账与会话，推进 loop；
//! - `revalidate` 在绑定变更后把受影响的边**重新打开**（绝不静默保留 ok）；
//! - `close` 只在可局部闭合时闭合，并写明这是**局部闭合**；
//! - `check` **独立复算**：不采信 loop.json 里的 status，重算摘要、重跑
//!   atlas-check 的既有规则、复核预算自洽。
//!
//! # 边界（非权威）
//!
//! 这个 crate 不执行模型、不训练、不干预、不联网、不替用户判断命题是否为真。
//! 闭合只是**局部闭合**：相对于本 loop 声明的义务与已声明的证据。
//! 它也不校验手算出来的数字在数学上是否正确——只校验它**被声明、被摘要绑定、
//! 且自洽**。
//!
//! # 落盘
//!
//! `$ATLAS_WORK/handcalc/<loop_id>/`：`loop.json`、`session.json`、
//! `ledger.json`、`evidence/<sha256>.json`、`receipts/<seq>.json`。
//! `$ATLAS_WORK` 未设置时 `open` 直接报错——绝不回落到当前目录或发布树内。

#![forbid(unsafe_code)]
#![warn(missing_docs)]
mod audit;
mod lifecycle;
mod loop_state;
mod obligation;
mod progress;

pub use audit::{obligation_ids, pending_edges};
pub use lifecycle::{list, next, open, show};
pub use progress::{close, narrow, revalidate, step};

pub use crate::store::HandcalcStore;

#[cfg(test)]
mod tests;

pub use atlas_handcalc_contract::*;
pub mod check;
pub mod edges;
pub mod store;

/// Independent recomputation of one loop.
///
/// The declared status in `loop.json` is **not** trusted: the closure is
/// re-derived from the ledger, the session and the receipts.
pub fn check(store: &HandcalcStore, loop_id: &str) -> Result<HandcalcCheckReport, HandcalcError> {
    check::recompute(store, loop_id)
}
