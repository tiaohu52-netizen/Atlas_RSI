//! 提取内核的性质检验。
//!
//! 运行时（crates/atlas-recursion）现在直接执行这个提取内核，所以这里检验的
//! 不再是"手写实现与提取实现是否一致"，而是提取内核本身是否满足 Lean 侧的
//! 接受判据。运行时与提取内核的差分检验搬到了运行时自己的测试里
//! （crates/atlas-recursion/tests/formal_verdict_differential.rs）：那里的比较
//! 仍然是两个可执行入口的比较，而这里守住的是定理的判据本身。

use atlas_formal_bridge::verdict::{verdict_of_flags, Verdict};

fn flags(satisfied: bool, refuted: bool, missing: bool) -> (&'static str, bool) {
    let verdict = verdict_of_flags(satisfied, refuted, missing);
    let token = match verdict {
        Verdict::AcceptedForReview => "accepted_for_review",
        Verdict::Rejected => "rejected",
        Verdict::Undetermined => "undetermined",
    };
    (token, verdict == Verdict::AcceptedForReview)
}

/// The accepted criterion of Atlas.Extract.verdictOfFlags_accepted_iff,
/// restated here so the extracted table is checked against the theorem and
/// not against itself.
fn lean_accepts(satisfied: bool, refuted: bool, missing: bool) -> bool {
    !refuted && !missing && satisfied
}

#[test]
fn extracted_satisfies_the_lean_accepted_criterion() {
    for satisfied in [false, true] {
        for refuted in [false, true] {
            for missing in [false, true] {
                let (token, accepted) = flags(satisfied, refuted, missing);
                assert_eq!(
                    accepted,
                    lean_accepts(satisfied, refuted, missing),
                    "satisfied={satisfied} refuted={refuted} missing={missing} token={token}"
                );
            }
        }
    }
}

#[test]
fn every_flag_pattern_has_a_verdict() {
    for satisfied in [false, true] {
        for refuted in [false, true] {
            for missing in [false, true] {
                let (token, _) = flags(satisfied, refuted, missing);
                assert!(["accepted_for_review", "rejected", "undetermined"].contains(&token));
            }
        }
    }
}

#[test]
fn refutation_dominates() {
    assert_eq!(verdict_of_flags(true, true, false), Verdict::Rejected);
    assert_eq!(verdict_of_flags(true, true, true), Verdict::Rejected);
    assert_eq!(verdict_of_flags(false, true, false), Verdict::Rejected);
    assert_eq!(verdict_of_flags(false, true, true), Verdict::Rejected);
}

#[test]
fn missing_evidence_is_never_accepted() {
    assert_eq!(verdict_of_flags(true, false, true), Verdict::Undetermined);
    assert_eq!(verdict_of_flags(false, false, true), Verdict::Undetermined);
    assert_eq!(verdict_of_flags(false, false, false), Verdict::Undetermined);
}
