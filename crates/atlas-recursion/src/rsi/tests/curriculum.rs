//! 难度课程的测试：冠军跨难度携带，难度不升被拒。

use super::*;

#[test]
fn curriculum_carries_the_champion_across_rising_difficulty() {
    let request = curriculum_request(7);
    let curriculum = run_curriculum(&request).expect("课程运行失败");
    assert_eq!(curriculum.schema, SCHEMA_RSI_CURRICULUM);
    assert_eq!(curriculum.stages.len(), 3);
    assert!(curriculum.monotone_difficulty);
    assert!(
        curriculum.stages[0].report.c1.established,
        "首阶段必须在自己的难度上真的上升：{:?}",
        curriculum.stages[0].report.c1
    );
    assert_eq!(
        curriculum.stages[1].report.request.starting.as_ref(),
        Some(&curriculum.stages[0].report.main.champion),
        "第 2 阶段必须从第 1 阶段冠军开始"
    );
    assert_eq!(
        curriculum.stages[2].report.request.starting.as_ref(),
        Some(&curriculum.stages[1].report.main.champion),
        "第 3 阶段必须从第 2 阶段冠军开始"
    );
    assert!(
        curriculum.stages[1].transfer.sealed_before > 0.0,
        "上一阶段冠军必须在新难度的 sealed 上有零样本读数"
    );
    assert!(
        curriculum.transfer_established,
        "迁移未成立：{:?}",
        curriculum
            .stages
            .iter()
            .map(|stage| &stage.transfer)
            .collect::<Vec<_>>()
    );
    assert!(
        curriculum_violations(&curriculum).is_empty(),
        "{:?}",
        curriculum_violations(&curriculum)
    );

    let mut tampered = curriculum.clone();
    tampered.stages[1].transfer.transfer_gain = 0.0;
    assert!(
        !curriculum_violations(&tampered).is_empty(),
        "手改迁移增益必须被抓出来"
    );
}

#[test]
fn curriculum_rejects_non_rising_difficulties() {
    let mut request = curriculum_request(7);
    request.difficulties = vec![3, 2];
    assert!(request.validate().is_err());
    assert!(run_curriculum(&request).is_err());
}
