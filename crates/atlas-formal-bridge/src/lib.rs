//! 由 Atlas Lean 形式化层提取的受信内核。
//!
//! 本 crate 的判定代码不是手写复刻：verdict_of_flags 由
//! atlas-formal/Conformance/emit_verdict.lean 的 Lean 内核判定表生成，
//! 生成器是 atlas-formal/scripts/generate_bridge.py。
//!
//! 定理出处：Atlas.Extract.verdictOfFlags_accepted_iff
//! （由 Atlas.Core.recomputeVerdict_accepted_iff 传递而来）。

mod generated_verdict;

pub mod verdict;
