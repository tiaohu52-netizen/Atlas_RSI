//! 冠军换代与棘轮的测试：发布与回滚、任务族覆盖、失效级联、链摘要与收敛读数。

use super::*;

#[test]
fn accepted_round_publishes_a_new_champion_and_rollback_keeps_the_old_one() {
    let report = run_rsi(&default_request()).expect("RSI 运行失败");
    for round in &report.main.rounds {
        if round.accepted {
            assert_ne!(
                round.champion_before_digest, round.champion_after_digest,
                "接受即发布新冠军，版本身份必须改变"
            );
        } else {
            assert_eq!(
                round.champion_before_digest, round.champion_after_digest,
                "回滚必须保留旧冠军"
            );
        }
    }
    let last = report.main.rounds.last().expect("至少一轮");
    assert_eq!(
        report.main.champion.digest(),
        last.champion_after_digest,
        "账本末端冠军必须就是已发布的版本"
    );
}

#[test]
fn families_cover_every_kind() {
    let capture = RsiCapture::capture(7, 3, split()).expect("捕获失败");
    let kinds: std::collections::BTreeSet<&str> = capture
        .train
        .tasks
        .iter()
        .map(|task| task.kind.as_str())
        .collect();
    assert_eq!(kinds.len(), crate::rsi::tasks::TASK_KINDS.len());
}

#[test]
fn round_verdict_and_instrument_invalidation_follow_the_ratchet() {
    let report = run_rsi(&default_request()).expect("RSI 运行失败");
    for round in &report.main.rounds {
        match (&round.edit, &round.verdict) {
            (None, None) => {
                assert!(
                    round.invalidation.is_none(),
                    "没有提案的轮次不应有仪器失效记录"
                );
            }
            (Some(_), Some(record)) => {
                let sealed = record
                    .evidence
                    .iter()
                    .find(|evidence| evidence.requirement == EVIDENCE_SEALED_RATCHET)
                    .expect("每轮裁定都必须带 sealed 证据");
                if round.accepted {
                    assert_eq!(record.verdict.value, VERDICT_ACCEPTED_FOR_REVIEW);
                    assert_eq!(sealed.status, EVIDENCE_SATISFIED);
                    let invalidation = round
                        .invalidation
                        .as_ref()
                        .expect("接受换代必须记录仪器失效级联");
                    assert!(
                        invalidation
                            .invalidated
                            .iter()
                            .any(|id| id == ARTIFACT_DEV_READING),
                        "换代后 dev 读数必须失效重验"
                    );
                    assert!(
                        invalidation
                            .retained
                            .iter()
                            .any(|id| id == ARTIFACT_PROGRAM_CATALOG),
                        "候选目录快照不应随换代失效"
                    );
                } else {
                    assert_eq!(record.verdict.value, VERDICT_REJECTED);
                    assert_eq!(sealed.status, EVIDENCE_REFUTED);
                    assert!(round.invalidation.is_none(), "回滚轮不应记录仪器失效级联");
                }
            }
            _ => panic!("提案与证据裁定必须成对出现"),
        }
    }
}

#[test]
fn chain_links_bind_rounds_and_tampering_is_detected() {
    let report = run_rsi(&default_request()).expect("RSI 运行失败");
    assert!(
        rsi_chain_violations(&report.main).is_empty(),
        "{:?}",
        rsi_chain_violations(&report.main)
    );
    assert!(
        rsi_chain_violations(&report.baseline).is_empty(),
        "{:?}",
        rsi_chain_violations(&report.baseline)
    );

    let mut broken_link = report.main.clone();
    broken_link.links[0].link = "sha256:deadbeef".into();
    assert!(
        !rsi_chain_violations(&broken_link).is_empty(),
        "篡改链摘要必须被抓住"
    );

    let mut broken_round = report.main.clone();
    broken_round.rounds[0].champion_after_digest = "sha256:deadbeef".into();
    assert!(
        !rsi_chain_violations(&broken_round).is_empty(),
        "替换账本轮次必须破坏链"
    );
    let mut broken_report = report.clone();
    broken_report.main.rounds[0].champion_after_digest = "sha256:deadbeef".into();
    assert!(
        !rsi_report_violations(&broken_report).is_empty(),
        "报告复算必须抓住被替换的轮次"
    );
}

#[test]
fn convergence_reads_the_terminal_champion() {
    let report = run_rsi(&default_request()).expect("RSI 运行失败");
    let unexplored = atlas_programs()
        .iter()
        .filter(|program| !report.main.champion.has_program(&program.name()))
        .count();
    assert_eq!(report.convergence.unexplored_programs, unexplored);
    assert_eq!(report.convergence.converged, unexplored == 0);
    assert!(!report.convergence.witness.trim().is_empty());
    let last_accepted = report
        .main
        .rounds
        .iter()
        .rev()
        .find(|round| round.accepted)
        .map(|round| round.round)
        .unwrap_or(0);
    assert_eq!(report.convergence.last_accepted_round, last_accepted);
}

#[test]
fn edit_without_program_is_rejected() {
    let env = env(5, 2);
    let edit = RsiEdit {
        kind: EDIT_ENABLE_PROGRAM.into(),
        program: None,
        table: BTreeMap::new(),
    };
    assert!(edit.validate().is_err(), "缺 program 字段必须具名拒绝");
    assert!(
        edit.apply(env.champion()).is_err(),
        "缺字段不能作用到仪器上"
    );
    assert!(env.candidate(&edit).is_err());
    assert!(
        edit.key().contains("missing"),
        "稳定键必须区分缺字段与空程序"
    );
}
