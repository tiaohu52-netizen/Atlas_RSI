//! dev / sealed 闸门判据的测试：回归拒绝、记忆化 dev 被 sealed 拒绝、结构违例拒绝。

use super::*;

#[test]
fn dev_gate_rejects_regression() {
    let before = score(6, 10, 0.31);
    let after = score(9, 10, 0.60);
    assert!(dev_accepts(&before, &after));
    assert!(!dev_accepts(&after, &before));
    // 同样答对 9 题但下界没有抬高：不算变强（噪声内）。
    assert!(!dev_accepts(&score(9, 10, 0.60), &score(9, 10, 0.55)));
}

#[test]
fn memorizing_dev_is_rejected_by_sealed() {
    let mut env = env(11, 4);
    env.begin_round();
    let table = env
        .capture()
        .dev
        .tasks
        .iter()
        .map(|task| (task.id.clone(), task.truth))
        .collect::<BTreeMap<_, _>>();
    let edit = RsiEdit::memorize(table);
    let selection = env.try_edits(&[edit]).expect("dev 竞争失败");
    let (_, dev_score) = selection.accepted.expect("背 dev 应通过 dev 闸");
    assert_eq!(dev_score.correct, dev_score.total, "back-dev 应在 dev 满分");
    let outcome = env.end_round(1).expect("轮末裁决失败");
    assert!(outcome.gaming, "sealed 必须拆穿背答案");
    assert!(outcome.rolled_back);
    assert!(!outcome.accepted);
    assert_eq!(
        outcome.sealed_after, outcome.sealed_before,
        "回滚后 sealed 必须回到轮首"
    );
}

#[test]
fn invalid_edit_is_rejected_by_structure() {
    let env = env(5, 2);
    let edit = RsiEdit::enable_program("no.such.program");
    assert!(edit.validate().is_err());
    assert!(env.candidate(&edit).is_err());
    assert_eq!(edit.kind, EDIT_ENABLE_PROGRAM);
}
