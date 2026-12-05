//! 运行时与 Lean 提取内核的差分检验。
//!
//! crates/atlas-recursion 的裁定函数现在执行 atlas-formal-bridge 里由 Lean
//! 内核判定表生成的提取核。本测试守住的是：运行时的公开入口与提取核给出
//! 同一个裁定。若有人把运行时改回手写的三态逻辑（或改坏提取核的调用），
//! 本测试立即变红。

use atlas_formal_bridge::verdict::recompute_verdict_value as extracted;
use atlas_recursion::proposal::recompute_verdict_value as runtime;

fn pool(kind: usize) -> Vec<String> {
    match kind {
        0 => vec![],
        1 => vec!["evidence-1".to_string()],
        _ => vec!["evidence-1".to_string(), "evidence-2".to_string()],
    }
}

#[test]
fn runtime_matches_the_extracted_kernel_on_every_emptiness_pattern() {
    for s in 0..3 {
        for r in 0..3 {
            for m in 0..3 {
                let satisfied = pool(s);
                let refuted = pool(r);
                let missing = pool(m);
                let got = runtime(&satisfied, &refuted, &missing);
                let want = extracted(&satisfied, &refuted, &missing);
                assert_eq!(
                    got, want,
                    "satisfied_kind={} refuted_kind={} missing_kind={}",
                    s, r, m
                );
            }
        }
    }
}

#[test]
fn runtime_verdict_is_refutation_dominant_and_fail_closed() {
    for s in 0..3 {
        for r in 0..3 {
            for m in 0..3 {
                let satisfied = pool(s);
                let refuted = pool(r);
                let missing = pool(m);
                let verdict = runtime(&satisfied, &refuted, &missing);
                let accepted = verdict == "accepted_for_review";
                let want = refuted.is_empty() && missing.is_empty() && !satisfied.is_empty();
                assert_eq!(
                    accepted, want,
                    "satisfied_kind={} refuted_kind={} missing_kind={}",
                    s, r, m
                );
            }
        }
    }
}
