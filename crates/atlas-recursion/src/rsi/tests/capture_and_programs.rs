//! 捕获与候选空间的测试：真值回收、起点仪器、程序枚举与切分隔离。

use super::*;

#[test]
fn planted_truth_is_recovered_by_the_formula_library() {
    for difficulty in 1..=4 {
        let capture =
            RsiCapture::capture(11, difficulty, split()).expect("捕获失败");
        let score = score_instrument(&full_instrument(), &capture.sealed.tasks);
        assert_eq!(
            score.correct, score.total,
            "难度 {difficulty}：公式库应能回收全部种植真值，实际 {score:?}"
        );
    }
}

#[test]
fn starting_instrument_is_silent_but_not_empty() {
    let capture = RsiCapture::capture(3, 3, split()).expect("捕获失败");
    let score = score_instrument(&RsiInstrument::starting(), &capture.sealed.tasks);
    assert_eq!(score.correct, 0, "起点不应凭空答对");
    assert_eq!(score.total, capture.sealed.tasks.len());
    assert!(score.total > 0);
}

#[test]
fn programs_are_enumerated_from_the_atlas_library() {
    let programs = atlas_programs();
    assert!(
        programs.len() >= 2,
        "公式库应给出多条可执行程序，实际 {}",
        programs.len()
    );
    let mut names = std::collections::BTreeSet::new();
    for program in programs {
        assert!(names.insert(program.name()), "程序名重复");
        assert!(!program.formulas.is_empty(), "程序不能为空链");
    }
}

#[test]
fn splits_are_disjoint_and_sealed_digest_is_stable() {
    let sizes = split();
    let left = RsiCapture::capture(2026, 4, sizes).expect("捕获失败");
    let right = RsiCapture::capture(2026, 4, sizes).expect("捕获失败");
    let other = RsiCapture::capture(2027, 4, sizes).expect("捕获失败");
    left.validate().expect("同种子捕获必须自洽");
    assert_eq!(left.digest(), right.digest(), "同种子捕获必须同一份");
    assert_ne!(
        left.sealed.digest(),
        other.sealed.digest(),
        "不同种子 sealed 必须不同"
    );
    assert_eq!(left.sealed.tasks.len(), sizes.sealed);
    assert_eq!(left.dev.tasks.len(), sizes.dev);
    assert_eq!(left.train.tasks.len(), sizes.train);
}
