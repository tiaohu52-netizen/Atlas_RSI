use super::*;
use crate::rsi::env::RsiSplitSizes;

fn request() -> RsiJumpRequest {
    RsiJumpRequest {
        seed: 7,
        difficulty: 3,
        split: RsiSplitSizes {
            train: 0,
            dev: 24,
            sealed: 40,
        },
        discovery_seed: 0x00AB_CDEF_0123_4567,
    }
}

#[test]
fn jump_burns_task_debt_and_generalizes() {
    let jump = run_jump(&request()).unwrap();
    assert!(jump.surface_tasks > 0);
    // 任务面含发现靶子：随带空间算不出一部分任务（债务非空）。
    assert!(jump.baseline_unsolvable > 0);
    // 发现公式扩展空间后，债务被燃烧，覆盖净增为正，封存通过率严格上升。
    assert!(jump.debt_burned > 0);
    assert!(jump.jump_delta > 0.0);
    assert!(jump.sealed_after > jump.sealed_before);
    assert!(jump.augmented_unsolvable < jump.baseline_unsolvable);
    assert!(!jump.new_programs.is_empty());
    assert!(jump.c6.established, "C6 应成立：{}", jump.c6.witness);
    assert!(jump.c6.burn_rate > 0.0);
    // 燃烧数守恒：扩展前后算不出的差就是燃烧数。
    assert_eq!(
        jump.debt_burned,
        jump.baseline_unsolvable - jump.augmented_unsolvable
    );
}

#[test]
fn jump_is_replayable() {
    let jump = run_jump(&request()).unwrap();
    assert!(jump_violations(&jump).is_empty(), "{:?}", jump_violations(&jump));
}

#[test]
fn jump_tamper_is_caught() {
    let mut jump = run_jump(&request()).unwrap();
    jump.debt_burned += 1;
    assert!(!jump_violations(&jump).is_empty());
}

#[test]
fn jump_capability_growth_is_monotone() {
    let jump = run_jump(&request()).unwrap();
    assert!(jump.augmented_solvable >= jump.baseline_solvable);
    assert_eq!(
        jump.baseline_solvable + jump.baseline_unsolvable,
        jump.surface_tasks
    );
    assert_eq!(
        jump.augmented_solvable + jump.augmented_unsolvable,
        jump.surface_tasks
    );
    // 新增程序确实来自发现公式（名字以 discovered_ 开头）。
    assert!(jump
        .new_programs
        .iter()
        .any(|name| name.starts_with("discovered_")));
}