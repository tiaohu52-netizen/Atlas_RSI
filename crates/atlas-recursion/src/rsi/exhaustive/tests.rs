//! 穷尽计算测试：零加载、可解性地图复算、摘要确定性。

use crate::rsi::env::{RsiCapture, RsiSplitSizes};
use crate::rsi::exhaustive::*;

fn small_capture() -> RsiCapture {
    RsiCapture::capture(
        7,
        3,
        RsiSplitSizes {
            train: 4,
            dev: 6,
            sealed: 8,
        },
    )
    .unwrap()
}

#[test]
fn exhaustive_is_sound_and_zero_load() {
    let request = RsiExhaustiveRequest {
        capture: small_capture(),
    };
    let report = run_exhaustive(&request).unwrap();
    assert!(exhaustive_violations(&report).is_empty());
    assert_eq!(report.receipt.model_loads, 0);
    assert_eq!(report.evaluations, report.programs * report.tasks_total);
    assert_eq!(report.tasks_total, 18);
    assert_eq!(
        report.solvable.len() + report.unsolvable.len(),
        report.tasks_total
    );
    assert!(report.programs > 0);
}

#[test]
fn deterministic_content_is_replayable() {
    let request = RsiExhaustiveRequest {
        capture: small_capture(),
    };
    let first = run_exhaustive(&request).unwrap();
    let second = run_exhaustive(&request).unwrap();
    // 耗时回执可不同，但确定性内容与摘要必须逐字一致。
    assert_eq!(first.solvable, second.solvable);
    assert_eq!(first.unsolvable, second.unsolvable);
    assert_eq!(first.solved_by, second.solved_by);
    assert_eq!(first.exhaustive_digest, second.exhaustive_digest);
}

#[test]
fn tampered_map_and_digest_are_caught() {
    let request = RsiExhaustiveRequest {
        capture: small_capture(),
    };
    let report = run_exhaustive(&request).unwrap();
    let mut tampered = report.clone();
    tampered.solvable.push("forged@task".into());
    assert!(exhaustive_violations(&tampered).iter().any(|v| v.contains("可穷尽面")));
    let mut tampered = report.clone();
    tampered.exhaustive_digest = "sha256:forged".into();
    assert!(exhaustive_violations(&tampered).iter().any(|v| v.contains("摘要")));
    let mut tampered = report.clone();
    tampered.receipt.model_loads = 1;
    assert!(exhaustive_violations(&tampered).iter().any(|v| v.contains("零模型加载")));
}