//! 环境与元效用的测试：未知起点程序拒绝，元效用从主链账本重算。

use super::*;

#[test]
fn env_rejects_unknown_starting_programs() {
    let capture = RsiCapture::capture(5, 2, split()).expect("捕获失败");
    let mut instrument = RsiInstrument::starting();
    instrument.enabled.insert("no.such.program".into());
    assert!(
        RsiEnv::from_capture_with_starting(capture, instrument).is_err(),
        "起始仪器启用未知程序必须被拒绝"
    );
}

#[test]
fn meta_utility_is_recomputed_from_the_main_ledger() {
    let report = run_rsi(&default_request()).expect("RSI 运行失败");
    let meta = &report.meta_utility;
    assert_eq!(meta.schema, SCHEMA_RSI_META_UTILITY);
    assert_eq!(meta.policy, report.main.policy);
    assert_eq!(meta.rounds as usize, report.main.rounds.len());

    let accepted = report
        .main
        .rounds
        .iter()
        .filter(|round| round.accepted)
        .count() as u32;
    assert_eq!(meta.accepted_rounds, accepted);
    let evaluated: usize = report
        .main
        .rounds
        .iter()
        .map(|round| round.candidates_evaluated)
        .sum();
    assert!(evaluated > 0, "候选评估数必须是实测值，不是占位");
    assert_eq!(meta.candidates_evaluated, evaluated);
    assert!(
        report
            .main
            .rounds
            .iter()
            .all(|round| round.candidates_evaluated <= 6),
        "单轮评估数不得超过候选预算"
    );
    assert!((meta.acceptance_rate - accepted as f64 / meta.rounds as f64).abs() < 1e-12);
    let first_sealed = report.main.rounds[0].sealed_before;
    assert!((meta.sealed_gain - (report.main.sealed_best - first_sealed)).abs() < 1e-12);
    assert!((meta.gain_per_candidate - meta.sealed_gain / evaluated as f64).abs() < 1e-12);
    assert!((meta.gain_per_round - meta.sealed_gain / meta.rounds as f64).abs() < 1e-12);
    assert!(meta_utility_violations(meta, &report.main).is_empty());
    assert!(rsi_report_violations(&report).is_empty());

    let mut tampered = report.clone();
    tampered.meta_utility.candidates_evaluated += 1;
    assert!(
        !rsi_report_violations(&tampered).is_empty(),
        "手改候选评估数必须被抓出来"
    );
}
