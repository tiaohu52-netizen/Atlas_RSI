//! 提取出的证据判定核，以及 Atlas 运行时使用的 token 约定。

pub use crate::generated_verdict::{verdict_of_flags, Verdict};

/// Atlas 运行时使用的裁定 token。
///
/// 这是 schema 层的命名约定，不是 Lean 提取内容：提取内容是"哪些 flag 组合
/// 判定为哪个裁定"，token 拼写由运行时 schema 固定。
pub fn verdict_token(verdict: Verdict) -> &'static str {
    match verdict {
        Verdict::AcceptedForReview => "accepted_for_review",
        Verdict::Rejected => "rejected",
        Verdict::Undetermined => "undetermined",
    }
}

/// 提取内核在运行时入口上的形态。
///
/// 与 crates/atlas-recursion 的 recompute_verdict_value 同签名，可直接替换
/// 手写实现；判定逻辑来自 Lean 提取表。
pub fn recompute_verdict_value(
    satisfied: &[String],
    refuted: &[String],
    missing: &[String],
) -> &'static str {
    verdict_token(verdict_of_flags(
        !satisfied.is_empty(),
        !refuted.is_empty(),
        !missing.is_empty(),
    ))
}
